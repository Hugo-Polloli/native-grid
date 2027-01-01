//! The handle owns a frozen topology. Inputs and outputs are contiguous,
//! nonoverlapping arrays valid for the duration of a call. Complex values
//! are adjacent real and imaginary doubles.
use super::buffers::{guard, read, write, Result};
use native_grid_pf::{
    AllBusFaults, Branch, Bus, BusType, Complex as C, Error, Network, Options, PowerFlow, Solution,
    SolutionRef, Source,
};
use std::panic::catch_unwind;

#[repr(C)]
pub struct Status {
    code: i32,
    steps: u32,
    mismatch: f64,
}

fn failure(e: Error) -> Status {
    let code = match e {
        Error::Invalid(_) => -1,
        Error::Linear(_) => -3,
        Error::Island(_) => 1,
        Error::NoConvergence {
            iterations,
            mismatch,
        } => {
            return Status {
                code: 2,
                steps: iterations as u32,
                mismatch,
            }
        }
        Error::ReactiveLimits { iterations } => {
            return Status {
                code: 3,
                steps: iterations as u32,
                mismatch: f64::INFINITY,
            }
        }
        Error::NonFinite => 4,
    };
    Status {
        code,
        steps: 0,
        mismatch: f64::INFINITY,
    }
}

#[no_mangle]
pub unsafe extern "C" fn ng_pf_create(
    n: usize,
    m: usize,
    shunt: *const C,
    ends: *const [usize; 2],
    params: *const [f64; 5],
) -> *mut Network {
    catch_unwind(|| {
        let lines = read(ends, m)
            .ok()?
            .iter()
            .zip(read(params, m).ok()?)
            .map(|(&[from, to], &[r, x, charging, tap, shift])| Branch {
                from,
                to,
                r,
                x,
                charging,
                tap,
                shift,
            })
            .collect();
        let net = Network::new(read(shunt, n).ok()?.to_vec(), lines).ok()?;
        Some(Box::into_raw(Box::new(net)))
    })
    .ok()
    .flatten()
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn ng_pf_destroy(net: *mut Network) {
    if !net.is_null() {
        drop(Box::from_raw(net));
    }
}

struct Output<'a> {
    voltage: &'a mut [C],
    injection: Option<&'a mut [C]>,
    limited: &'a mut [i8],
    status: &'a mut Status,
}

impl Output<'_> {
    fn store(self, result: std::result::Result<Solution, Error>) {
        match result {
            Ok(sol) => self.store_ref(Ok(SolutionRef {
                voltage: &sol.voltage,
                injection: &sol.injection,
                limited: &sol.limited,
                iterations: sol.iterations,
                mismatch: sol.mismatch,
            })),
            Err(e) => self.store_ref(Err(e)),
        }
    }

    fn store_ref(self, result: std::result::Result<SolutionRef<'_>, Error>) {
        *self.status = match result {
            Ok(sol) => {
                self.voltage.copy_from_slice(sol.voltage);
                if let Some(s) = self.injection {
                    s.copy_from_slice(sol.injection);
                }
                self.limited.copy_from_slice(sol.limited);
                Status {
                    code: 0,
                    steps: sol.iterations as u32,
                    mismatch: sol.mismatch,
                }
            }
            Err(e) => {
                self.voltage.fill(C::new(f64::NAN, f64::NAN));
                if let Some(s) = self.injection {
                    s.fill(C::new(f64::NAN, f64::NAN));
                }
                self.limited.fill(0);
                failure(e)
            }
        };
    }
}

unsafe fn pf_solve_impl(
    net: *const Network,
    spec: *const [f64; 6],
    v0: *const C,
    count: usize,
    cuts: *const usize,
    tolerance: f64,
    max_steps: u32,
    limits: u8,
    threads: usize,
    exact_only: bool,
    voltage: *mut C,
    injection: *mut C,
    side: *mut i8,
    status: *mut Status,
) -> i32 {
    guard(|| {
        let grid = net.as_ref().ok_or(-1)?;
        let n = grid.buses();
        let len = n.checked_mul(count).ok_or(-1)?;
        if limits > 1 || threads == 0 || count == 0 || (cuts.is_null() && count != 1) {
            return Err(-1);
        }
        let buses = read(spec, n)?
            .iter()
            .map(|&[k, p, q, vm, q_min, q_max]| {
                let kind = match k {
                    1. => BusType::Pq,
                    2. => BusType::Pv,
                    3. => BusType::Slack,
                    _ => return Err(-1),
                };
                Ok(Bus {
                    kind,
                    p,
                    q,
                    vm,
                    q_min,
                    q_max,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let initial = if v0.is_null() {
            None
        } else {
            Some(read(v0, n)?)
        };
        let opts = Options {
            tolerance,
            max_steps: max_steps as usize,
            reactive_limits: limits == 1,
        };
        let mut injections = if injection.is_null() {
            None
        } else {
            Some(write(injection, len)?.chunks_exact_mut(n))
        };
        let mut output = write(voltage, len)?
            .chunks_exact_mut(n)
            .zip(write(side, len)?.chunks_exact_mut(n))
            .zip(write(status, count)?)
            .map(|((voltage, limited), status)| Output {
                voltage,
                injection: injections.as_mut().and_then(Iterator::next),
                limited,
                status,
            });
        if cuts.is_null() {
            let sol = PowerFlow::new(grid).solve(&buses, initial, None, opts);
            output.next().ok_or(-1)?.store(sol);
        } else {
            let jobs = read(cuts, count)?.iter().copied().zip(output);
            if let Some(base) = initial {
                if exact_only {
                    grid.screen_exact_into_ref(&buses, base, jobs, opts, threads, Output::store_ref);
                } else {
                    grid.screen_into_ref(&buses, base, jobs, opts, threads, Output::store_ref);
                }
            } else {
                let mut solver = PowerFlow::new(grid);
                for (cut, out) in jobs {
                    out.store(solver.solve(&buses, None, Some(cut), opts));
                }
            }
        }
        Ok(())
    })
}

/// A null cuts pointer and count=1 select the intact grid. Every other
/// row is an independent single outage, optionally starting from v0.
/// A null injection pointer omits the output bus powers.
#[no_mangle]
pub unsafe extern "C" fn ng_pf_solve(
    net: *const Network,
    spec: *const [f64; 6],
    v0: *const C,
    count: usize,
    cuts: *const usize,
    tolerance: f64,
    max_steps: u32,
    limits: u8,
    threads: usize,
    voltage: *mut C,
    injection: *mut C,
    side: *mut i8,
    status: *mut Status,
) -> i32 {
    pf_solve_impl(
        net, spec, v0, count, cuts, tolerance, max_steps, limits, threads, false, voltage,
        injection, side, status,
    )
}

/// Exact-Newton variant of `ng_pf_solve` that bypasses the Woodbury screening fast path.
#[no_mangle]
pub unsafe extern "C" fn ng_pf_solve_exact(
    net: *const Network,
    spec: *const [f64; 6],
    v0: *const C,
    count: usize,
    cuts: *const usize,
    tolerance: f64,
    max_steps: u32,
    limits: u8,
    threads: usize,
    voltage: *mut C,
    injection: *mut C,
    side: *mut i8,
    status: *mut Status,
) -> i32 {
    pf_solve_impl(
        net, spec, v0, count, cuts, tolerance, max_steps, limits, threads, true, voltage,
        injection, side, status,
    )
}

unsafe fn sources(count: usize, bus: *const usize, z: *const C) -> Result<Vec<Source>> {
    Ok(read(bus, count)?
        .iter()
        .zip(read(z, count)?)
        .map(|(&bus, &impedance)| Source { bus, impedance })
        .collect())
}

#[no_mangle]
pub unsafe extern "C" fn ng_pf_impedance(
    net: *const Network,
    ns: usize,
    source_bus: *const usize,
    source_z: *const C,
    nh: usize,
    order: *const f64,
    nk: usize,
    buses: *const usize,
    nc: usize,
    capacitors: *const usize,
    value: *mut C,
    error: *mut f64,
) -> i32 {
    guard(|| {
        let net = net.as_ref().ok_or(-1)?;
        let len = nh.checked_mul(nk).ok_or(-1)?;
        let value = write(value, len)?;
        let sources = sources(ns, source_bus, source_z)?;
        let orders = read(order, nh)?;
        let buses = read(buses, nk)?;
        let caps = if nc == 0 { &[] } else { read(capacitors, nc)? };
        // A null error output explicitly requests only the driving-point values.
        if error.is_null() {
            let z = net
                .impedance_values_with_caps(&sources, orders, buses, caps)
                .map_err(|e| failure(e).code)?;
            value.copy_from_slice(&z);
            return Ok(());
        }
        let error = write(error, len)?;
        let entries = net
            .impedance_sweep_with_caps(&sources, orders, buses, caps)
            .map_err(|e| failure(e).code)?;
        for (i, x) in entries.into_iter().enumerate() {
            value[i] = x.value;
            error[i] = x.backward_error;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn ng_pf_fault(
    net: *const Network,
    ns: usize,
    source_bus: *const usize,
    source_z: *const C,
    v0: *const C,
    bus: usize,
    r: f64,
    x: f64,
    voltage: *mut C,
    result: *mut C,
    error: *mut f64,
) -> i32 {
    guard(|| {
        let net = net.as_ref().ok_or(-1)?;
        let n = net.buses();
        let sol = net
            .three_phase_fault(
                &sources(ns, source_bus, source_z)?,
                read(v0, n)?,
                bus,
                C::new(r, x),
            )
            .map_err(|e| failure(e).code)?;
        write(voltage, n)?.copy_from_slice(&sol.voltage);
        write(result, 2)?.copy_from_slice(&[sol.driving_point.value, sol.current]);
        write(error, 1)?[0] = sol.driving_point.backward_error;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn ng_pf_driving_point(
    net: *const Network,
    ns: usize,
    source_bus: *const usize,
    source_z: *const C,
    order: f64,
    nc: usize,
    capacitors: *const usize,
    z_diag: *mut C,
) -> i32 {
    guard(|| {
        let net = net.as_ref().ok_or(-1)?;
        let n = net.buses();
        let out = write(z_diag, n)?;
        let z = net
            .driving_point_impedances_with_caps(
                &sources(ns, source_bus, source_z)?,
                order,
                if nc == 0 { &[] } else { read(capacitors, nc)? },
            )
            .map_err(|e| failure(e).code)?;
        out.copy_from_slice(&z);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn ng_pf_all_bus_faults(
    net: *const Network,
    ns: usize,
    source_bus: *const usize,
    source_z: *const C,
    v0: *const C,
    r: f64,
    x: f64,
    z_diag: *mut C,
    current: *mut C,
) -> i32 {
    guard(|| {
        let net = net.as_ref().ok_or(-1)?;
        let n = net.buses();
        let (out_z, out_i) = (write(z_diag, n)?, write(current, n)?);
        let AllBusFaults {
            driving_point,
            current: fault_i,
        } = net
            .all_bus_faults(
                &sources(ns, source_bus, source_z)?,
                read(v0, n)?,
                C::new(r, x),
            )
            .map_err(|e| failure(e).code)?;
        out_z.copy_from_slice(&driving_point);
        out_i.copy_from_slice(&fault_i);
        Ok(())
    })
}
