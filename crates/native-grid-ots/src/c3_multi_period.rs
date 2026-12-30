//! Utility-scale multi-period ARPA-E GO Competition Challenge 3 discrete control engine.
//!
//! Provides zero-dependency multi-threaded (`std::thread::scope`) primitives for:
//! - Exact multi-period KKT Envelope Theorem sensitivities `(dJ*/dtap, dJ*/dphi, dJ*/dbs, dJ*/dgs)`
//!   across `T` periods (supporting both shared-topology and time-varying branch admittances).
//! - Fast sparse-control multi-period sensitivity evaluation and global/per-period Top-K candidate
//!   move ranking across C3 controllable shunts (`step_lb`, `step_ub`, `gs_step`, `bs_step`),
//!   discrete or continuous transformer tap ratios (`tau`), and phase shifters (`phi`).
//! - Conflict-free multi-shunt per-bus elastic Q-mismatch jump projection.
//! - Greedy batch step selection with per-bus guardrails and exact asymmetric C3 pi-model
//!   admittance (`recompute_admittance_c3`) + bus-period shunt assembly.
//! - Closed-loop multi-round greedy/coordinate-ascent optimization with adaptive batch halving
//!   and single-coordinate polish.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::thread;

use crate::discrete::{
    branch_tap_phi_sensitivity, bus_shunt_sensitivities, recompute_admittance_c3, snap_oltc_tap,
    snap_pst_shift,
};

/// Resolve effective worker thread count (`0` => `std::thread::available_parallelism()`).
#[inline]
pub(crate) fn resolve_threads(n_threads: usize, max_items: usize) -> usize {
    if max_items <= 1 {
        return 1;
    }
    let hw = if n_threads == 0 {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        n_threads
    };
    hw.max(1).min(max_items)
}

/// Shared vs per-period input layout for multi-period batch operations.
#[derive(Copy, Clone, Debug)]
pub enum PeriodSlice<'a, T> {
    /// Single slice reused identically across all `T` periods.
    Shared(&'a [T]),
    /// Flattened period-major slice of length `T * stride` (`t * stride + idx`).
    PerPeriod(&'a [T]),
}

impl<'a, T> PeriodSlice<'a, T> {
    /// Validate slice length against `(num_periods, stride)`.
    #[inline]
    pub fn validate(&self, num_periods: usize, stride: usize, name: &str) -> Result<(), String> {
        match self {
            PeriodSlice::Shared(s) => {
                if s.len() != stride {
                    return Err(format!(
                        "{name}: expected shared length {stride}, got {}",
                        s.len()
                    ));
                }
            }
            PeriodSlice::PerPeriod(s) => {
                let expected = num_periods
                    .checked_mul(stride)
                    .ok_or_else(|| format!("{name}: dimension overflow"))?;
                if s.len() != expected {
                    return Err(format!(
                        "{name}: expected per-period length {expected} ({num_periods} x {stride}), got {}",
                        s.len()
                    ));
                }
            }
        }
        Ok(())
    }

    /// Borrow the slice for period `t` (caller must have validated lengths).
    #[inline]
    pub fn period(&self, t: usize, stride: usize) -> &'a [T] {
        match self {
            PeriodSlice::Shared(s) => s,
            PeriodSlice::PerPeriod(s) => &s[t * stride..(t + 1) * stride],
        }
    }
}

/// ARPA-E C3 switched-shunt device specification.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct C3ShuntSpec {
    /// Original (unranked) bus index `0..n_bus`.
    pub bus: usize,
    /// Conductance per integer step (pu/step).
    pub gs_step: f64,
    /// Susceptance per integer step (pu/step; positive = capacitor, negative = reactor).
    pub bs_step: f64,
    /// Minimum integer step (`sh_u_st_min`).
    pub step_lb: i32,
    /// Maximum integer step (`sh_u_st_max`).
    pub step_ub: i32,
}

impl C3ShuntSpec {
    /// Returns `true` if this shunt has at least two feasible integer steps and non-zero admittance.
    #[inline]
    pub fn is_controllable(&self) -> bool {
        self.step_ub > self.step_lb
            && (self.bs_step.abs() > 1e-15 || self.gs_step.abs() > 1e-15)
    }

    /// Clamp an integer step onto `[step_lb, step_ub]` (if bounds are inverted, returns `step_lb`).
    #[inline]
    pub fn clamp_step(&self, step: i32) -> i32 {
        if self.step_ub <= self.step_lb {
            self.step_lb
        } else {
            step.clamp(self.step_lb, self.step_ub)
        }
    }

    /// Return `(gs, bs)` contribution (pu) at integer step `step`.
    #[inline]
    pub fn admittance_at(&self, step: i32) -> (f64, f64) {
        let s = f64::from(step);
        (self.gs_step * s, self.bs_step * s)
    }

    /// Snap a continuous target susceptance `target_bs` onto the nearest feasible C3 integer step.
    #[inline]
    pub fn snap_step_from_bs(&self, target_bs: f64) -> i32 {
        if self.bs_step.abs() <= 1e-15 || self.step_ub <= self.step_lb {
            return self.step_lb;
        }
        let raw = (target_bs / self.bs_step).round();
        if !raw.is_finite() {
            return self.step_lb;
        }
        let clamped = raw.clamp(f64::from(self.step_lb), f64::from(self.step_ub));
        self.clamp_step(clamped as i32)
    }
}

/// ARPA-E C3 two-winding transformer / phase-shifter specification with asymmetric pi parameters.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct C3TransformerSpec {
    /// Original (unranked) branch index `0..n_branch`.
    pub branch: usize,
    /// Series conductance `g_sr` (pu).
    pub g_sr: f64,
    /// Series susceptance `b_sr` (pu).
    pub b_sr: f64,
    /// Total charging susceptance `b_ch` (pu).
    pub b_ch: f64,
    /// From-side shunt conductance `g_fr` (pu).
    pub g_fr: f64,
    /// From-side shunt susceptance `b_fr` (pu).
    pub b_fr: f64,
    /// To-side shunt conductance `g_to` (pu).
    pub g_to: f64,
    /// To-side shunt susceptance `b_to` (pu).
    pub b_to: f64,
    /// Squared thermal rating `rate_sq` (pu^2; `f64::INFINITY` if unrated).
    pub rate_sq: f64,
    /// Minimum tap ratio `tau_min` (`> 0`).
    pub tau_min: f64,
    /// Maximum tap ratio `tau_max` (`>= tau_min`).
    pub tau_max: f64,
    /// Uniform discrete OLTC tap lattice step (pu). Set `<= 0.0` for continuous C3 tap control.
    pub tau_step: f64,
    /// Minimum phase-shift angle `phi_min` (rad).
    pub phi_min: f64,
    /// Maximum phase-shift angle `phi_max` (rad, `>= phi_min`).
    pub phi_max: f64,
    /// Uniform discrete PST lattice step (rad). Set `<= 0.0` for continuous C3 phase control.
    pub phi_step: f64,
}

impl C3TransformerSpec {
    /// Returns `true` if tap ratio `tau` has a non-degenerate control range.
    #[inline]
    pub fn is_tap_controllable(&self) -> bool {
        self.tau_min.is_finite()
            && self.tau_max.is_finite()
            && self.tau_min > 0.0
            && self.tau_max > self.tau_min + 1e-12
    }

    /// Returns `true` if phase shift `phi` has a non-degenerate control range.
    #[inline]
    pub fn is_phi_controllable(&self) -> bool {
        self.phi_min.is_finite()
            && self.phi_max.is_finite()
            && self.phi_max > self.phi_min + 1e-12
    }

    /// Clamp (and snap when `tau_step > 0.0`) a tap ratio onto the feasible C3 domain.
    #[inline]
    pub fn snap_tap(&self, tau: f64) -> f64 {
        if self.tau_max <= self.tau_min {
            return self.tau_min;
        }
        if self.tau_step > 0.0 {
            snap_oltc_tap(tau, self.tau_min, self.tau_max, self.tau_step)
        } else {
            tau.clamp(self.tau_min, self.tau_max)
        }
    }

    /// Clamp (and snap when `phi_step > 0.0`) a phase shift onto the feasible C3 domain.
    #[inline]
    pub fn snap_phi(&self, phi: f64) -> f64 {
        if self.phi_max <= self.phi_min {
            return self.phi_min;
        }
        if self.phi_step > 0.0 {
            snap_pst_shift(phi, self.phi_min, self.phi_max, self.phi_step)
        } else {
            phi.clamp(self.phi_min, self.phi_max)
        }
    }

    /// Compute the exact 9-element native-grid admittance row `[Gff, Bff, Gft, Bft, Gtt, Btt, Gtf, Btf, rate_sq]`
    /// using the exact ARPA-E C3 asymmetric pi model.
    #[inline]
    pub fn recompute_admittance(&self, tau: f64, phi: f64) -> [f64; 9] {
        recompute_admittance_c3(
            self.g_sr,
            self.b_sr,
            self.b_ch,
            self.g_fr,
            self.b_fr,
            self.g_to,
            self.b_to,
            tau,
            phi,
            self.rate_sq,
        )
    }
}

/// Exact first-order KKT Envelope Theorem sensitivity `dJ* / d(u_st)` ($/step) for a single C3 shunt.
///
/// Negative values mean increasing the integer step `u_st` reduces minimized OPF cost
/// (equivalently increases C3 market surplus).
#[inline]
pub fn c3_shunt_step_sensitivity(
    shunt: &C3ShuntSpec,
    bus_row: [f64; 6],
    cost_scale: f64,
) -> f64 {
    let (dj_dbs, dj_dgs) = bus_shunt_sensitivities(bus_row, cost_scale);
    dj_dbs * shunt.bs_step + dj_dgs * shunt.gs_step
}

/// Flattened period-major exact KKT Envelope Theorem sensitivities across all `T` periods.
#[derive(Clone, Debug)]
pub struct MultiPeriodSensitivities {
    pub num_periods: usize,
    pub num_buses: usize,
    pub num_branches: usize,
    /// `dJ_t* / d(tap_e)` in `$/pu`, length `T * M`.
    pub dj_dtap: Vec<f64>,
    /// `dJ_t* / d(phi_e)` in `$/rad`, length `T * M`.
    pub dj_dphi: Vec<f64>,
    /// `dJ_t* / d(bs_b)` in `$/pu`, length `T * N`.
    pub dj_dbs: Vec<f64>,
    /// `dJ_t* / d(gs_b)` in `$/pu`, length `T * N`.
    pub dj_dgs: Vec<f64>,
}

impl MultiPeriodSensitivities {
    #[inline]
    pub fn period_dj_dtap(&self, t: usize) -> &[f64] {
        let m = self.num_branches;
        &self.dj_dtap[t * m..(t + 1) * m]
    }

    #[inline]
    pub fn period_dj_dphi(&self, t: usize) -> &[f64] {
        let m = self.num_branches;
        &self.dj_dphi[t * m..(t + 1) * m]
    }

    #[inline]
    pub fn period_dj_dbs(&self, t: usize) -> &[f64] {
        let n = self.num_buses;
        &self.dj_dbs[t * n..(t + 1) * n]
    }

    #[inline]
    pub fn period_dj_dgs(&self, t: usize) -> &[f64] {
        let n = self.num_buses;
        &self.dj_dgs[t * n..(t + 1) * n]
    }
}

/// Zero-allocation variant of [`compute_multi_period_sensitivities`] writing into caller-provided
/// period-major buffers (`out_dj_dtap`, `out_dj_dphi` of length `T * M`; `out_dj_dbs`, `out_dj_dgs`
/// of length `T * N`). Eliminates OS page-fault overhead on repeated utility-scale polish rounds.
#[allow(clippy::too_many_arguments)]
pub fn compute_multi_period_sensitivities_into(
    num_periods: usize,
    num_buses: usize,
    ends: &[[usize; 2]],
    lines: PeriodSlice<'_, [f64; 9]>,
    tap_ratio: PeriodSlice<'_, f64>,
    bus_sol: &[[f64; 6]],
    thermal_sol: &[[f64; 2]],
    cost_scales: &[f64],
    n_threads: usize,
    out_dj_dtap: &mut [f64],
    out_dj_dphi: &mut [f64],
    out_dj_dbs: &mut [f64],
    out_dj_dgs: &mut [f64],
) -> Result<(), String> {
    let m = ends.len();
    if num_periods == 0 || num_buses == 0 {
        return Ok(());
    }

    lines.validate(num_periods, m, "lines")?;
    tap_ratio.validate(num_periods, m, "tap_ratio")?;

    let expected_bus = num_periods
        .checked_mul(num_buses)
        .ok_or_else(|| "bus_sol dimension overflow".to_string())?;
    let expected_br = num_periods
        .checked_mul(m)
        .ok_or_else(|| "thermal_sol dimension overflow".to_string())?;
    if bus_sol.len() != expected_bus {
        return Err(format!(
            "bus_sol: expected length {expected_bus} ({num_periods} x {num_buses}), got {}",
            bus_sol.len()
        ));
    }
    if thermal_sol.len() != expected_br {
        return Err(format!(
            "thermal_sol: expected length {expected_br} ({num_periods} x {m}), got {}",
            thermal_sol.len()
        ));
    }
    if out_dj_dtap.len() != expected_br || out_dj_dphi.len() != expected_br {
        return Err(format!(
            "out_dj_dtap/dphi: expected length {expected_br}, got {}/{}",
            out_dj_dtap.len(),
            out_dj_dphi.len()
        ));
    }
    if out_dj_dbs.len() != expected_bus || out_dj_dgs.len() != expected_bus {
        return Err(format!(
            "out_dj_dbs/dgs: expected length {expected_bus}, got {}/{}",
            out_dj_dbs.len(),
            out_dj_dgs.len()
        ));
    }
    if cost_scales.len() != 1 && cost_scales.len() != num_periods {
        return Err(format!(
            "cost_scales: expected length 1 or {num_periods}, got {}",
            cost_scales.len()
        ));
    }
    for (i, &cs) in cost_scales.iter().enumerate() {
        if !(cs > 0.0 && cs.is_finite()) {
            return Err(format!("cost_scales[{i}] must be positive and finite, got {cs}"));
        }
    }
    for (e, &[f, t]) in ends.iter().enumerate() {
        if f >= num_buses || t >= num_buses {
            return Err(format!(
                "ends[{e}] = [{f}, {t}] out of range for num_buses={num_buses}"
            ));
        }
    }

    // Single-period large-grid path: parallelize across chunks of buses/branches directly.
    if num_periods == 1 {
        let cs = cost_scales[0];
        let lines_0 = lines.period(0, m);
        let taps_0 = tap_ratio.period(0, m);
        let work = num_buses + m;
        let threads = if work >= 4096 {
            resolve_threads(n_threads, m.max(num_buses))
        } else {
            1
        };
        if threads <= 1 {
            for i in 0..num_buses {
                let (dbs, dgs) = bus_shunt_sensitivities(bus_sol[i], cs);
                out_dj_dbs[i] = dbs;
                out_dj_dgs[i] = dgs;
            }
            for e in 0..m {
                let (dt, dp) = branch_tap_phi_sensitivity(
                    ends[e],
                    lines_0[e],
                    taps_0[e],
                    bus_sol,
                    thermal_sol[e],
                    cs,
                );
                out_dj_dtap[e] = dt;
                out_dj_dphi[e] = dp;
            }
        } else {
            let bus_chunk = num_buses.div_ceil(threads).max(1);
            let br_chunk = m.div_ceil(threads).max(1);
            thread::scope(|scope| {
                let mut dbs_rest = &mut *out_dj_dbs;
                let mut dgs_rest = &mut *out_dj_dgs;
                let mut dtap_rest = &mut *out_dj_dtap;
                let mut dphi_rest = &mut *out_dj_dphi;

                for tid in 0..threads {
                    let b_start = (tid * bus_chunk).min(num_buses);
                    let b_len = ((tid + 1) * bus_chunk).min(num_buses) - b_start;
                    let (dbs_c, next_dbs) = dbs_rest.split_at_mut(b_len);
                    let (dgs_c, next_dgs) = dgs_rest.split_at_mut(b_len);
                    dbs_rest = next_dbs;
                    dgs_rest = next_dgs;

                    let e_start = (tid * br_chunk).min(m);
                    let e_len = ((tid + 1) * br_chunk).min(m) - e_start;
                    let (dtap_c, next_dtap) = dtap_rest.split_at_mut(e_len);
                    let (dphi_c, next_dphi) = dphi_rest.split_at_mut(e_len);
                    dtap_rest = next_dtap;
                    dphi_rest = next_dphi;

                    if b_len == 0 && e_len == 0 {
                        continue;
                    }
                    scope.spawn(move || {
                        for k in 0..b_len {
                            let (dbs, dgs) = bus_shunt_sensitivities(bus_sol[b_start + k], cs);
                            dbs_c[k] = dbs;
                            dgs_c[k] = dgs;
                        }
                        for k in 0..e_len {
                            let e = e_start + k;
                            let (dt, dp) = branch_tap_phi_sensitivity(
                                ends[e],
                                lines_0[e],
                                taps_0[e],
                                bus_sol,
                                thermal_sol[e],
                                cs,
                            );
                            dtap_c[k] = dt;
                            dphi_c[k] = dp;
                        }
                    });
                }
            });
        }
        return Ok(());
    }

    // Multi-period path: parallelize across periods in contiguous blocks.
    let total_work = expected_bus + expected_br;
    let threads = if total_work >= 4096 {
        resolve_threads(n_threads, num_periods)
    } else {
        1
    };

    let fill_periods = |t_start: usize,
                        t_count: usize,
                        dbs_out: &mut [f64],
                        dgs_out: &mut [f64],
                        dtap_out: &mut [f64],
                        dphi_out: &mut [f64]| {
        for local_t in 0..t_count {
            let t = t_start + local_t;
            let cs = if cost_scales.len() == 1 {
                cost_scales[0]
            } else {
                cost_scales[t]
            };
            let b_sol = &bus_sol[t * num_buses..(t + 1) * num_buses];
            let th_sol = &thermal_sol[t * m..(t + 1) * m];
            let l_t = lines.period(t, m);
            let tap_t = tap_ratio.period(t, m);

            let dbs_t = &mut dbs_out[local_t * num_buses..(local_t + 1) * num_buses];
            let dgs_t = &mut dgs_out[local_t * num_buses..(local_t + 1) * num_buses];
            for i in 0..num_buses {
                let (dbs, dgs) = bus_shunt_sensitivities(b_sol[i], cs);
                dbs_t[i] = dbs;
                dgs_t[i] = dgs;
            }

            let dtap_t = &mut dtap_out[local_t * m..(local_t + 1) * m];
            let dphi_t = &mut dphi_out[local_t * m..(local_t + 1) * m];
            for e in 0..m {
                let (dt, dp) =
                    branch_tap_phi_sensitivity(ends[e], l_t[e], tap_t[e], b_sol, th_sol[e], cs);
                dtap_t[e] = dt;
                dphi_t[e] = dp;
            }
        }
    };

    if threads <= 1 {
        fill_periods(
            0,
            num_periods,
            out_dj_dbs,
            out_dj_dgs,
            out_dj_dtap,
            out_dj_dphi,
        );
    } else {
        let p_chunk = num_periods.div_ceil(threads).max(1);
        thread::scope(|scope| {
            let mut dbs_rest = &mut *out_dj_dbs;
            let mut dgs_rest = &mut *out_dj_dgs;
            let mut dtap_rest = &mut *out_dj_dtap;
            let mut dphi_rest = &mut *out_dj_dphi;

            let mut t_start = 0usize;
            while t_start < num_periods {
                let t_count = p_chunk.min(num_periods - t_start);
                let (dbs_c, next_dbs) = dbs_rest.split_at_mut(t_count * num_buses);
                let (dgs_c, next_dgs) = dgs_rest.split_at_mut(t_count * num_buses);
                let (dtap_c, next_dtap) = dtap_rest.split_at_mut(t_count * m);
                let (dphi_c, next_dphi) = dphi_rest.split_at_mut(t_count * m);
                dbs_rest = next_dbs;
                dgs_rest = next_dgs;
                dtap_rest = next_dtap;
                dphi_rest = next_dphi;

                let ts = t_start;
                scope.spawn(move || {
                    fill_periods(ts, t_count, dbs_c, dgs_c, dtap_c, dphi_c);
                });
                t_start += t_count;
            }
        });
    }

    Ok(())
}

/// Compute exact O(T * (|V| + |E|)) KKT Envelope Theorem sensitivities across all `T` periods
/// in parallel (deterministic, bit-identical to serial `compute_discrete_sensitivities_ex`).
///
/// - `num_periods`: number of time periods `T`
/// - `num_buses`: number of buses `N`
/// - `ends`: `[M][2]` original bus endpoint indices
/// - `lines`: shared `[M][9]` or per-period `[T * M][9]` branch admittance rows
/// - `tap_ratio`: shared `[M]` or per-period `[T * M]` branch tap ratios
/// - `bus_sol`: `[T * N][6]` period-major `[vm, va, lp, lq, mv, ma]`
/// - `thermal_sol`: `[T * M][2]` period-major `[mu_sf, mu_st]`
/// - `cost_scales`: length `1` (shared) or length `T` (per-period positive cost scale)
/// - `n_threads`: worker threads (`0` = auto)
#[allow(clippy::too_many_arguments)]
pub fn compute_multi_period_sensitivities(
    num_periods: usize,
    num_buses: usize,
    ends: &[[usize; 2]],
    lines: PeriodSlice<'_, [f64; 9]>,
    tap_ratio: PeriodSlice<'_, f64>,
    bus_sol: &[[f64; 6]],
    thermal_sol: &[[f64; 2]],
    cost_scales: &[f64],
    n_threads: usize,
) -> Result<MultiPeriodSensitivities, String> {
    let m = ends.len();
    if num_periods == 0 || num_buses == 0 {
        return Ok(MultiPeriodSensitivities {
            num_periods,
            num_buses,
            num_branches: m,
            dj_dtap: Vec::new(),
            dj_dphi: Vec::new(),
            dj_dbs: Vec::new(),
            dj_dgs: Vec::new(),
        });
    }
    let expected_bus = num_periods
        .checked_mul(num_buses)
        .ok_or_else(|| "bus_sol dimension overflow".to_string())?;
    let expected_br = num_periods
        .checked_mul(m)
        .ok_or_else(|| "thermal_sol dimension overflow".to_string())?;
    let mut dj_dtap = vec![0.0; expected_br];
    let mut dj_dphi = vec![0.0; expected_br];
    let mut dj_dbs = vec![0.0; expected_bus];
    let mut dj_dgs = vec![0.0; expected_bus];

    compute_multi_period_sensitivities_into(
        num_periods,
        num_buses,
        ends,
        lines,
        tap_ratio,
        bus_sol,
        thermal_sol,
        cost_scales,
        n_threads,
        &mut dj_dtap,
        &mut dj_dphi,
        &mut dj_dbs,
        &mut dj_dgs,
    )?;

    Ok(MultiPeriodSensitivities {
        num_periods,
        num_buses,
        num_branches: m,
        dj_dtap,
        dj_dphi,
        dj_dbs,
        dj_dgs,
    })
}

/// Assemble period-major bus shunts `[T * N][2]` (`[gs_pu, bs_pu]`) in parallel from
/// optional fixed base shunts plus C3 integer shunt steps `shunt_steps_t` (`T * n_sh`).
///
/// The resulting buffer can be passed directly into `native-grid-mp`'s `mp_set_bus_period_shunts`.
pub fn assemble_multi_period_bus_shunts(
    num_periods: usize,
    num_buses: usize,
    base_bus_shunts: Option<&[[f64; 2]]>,
    shunts: &[C3ShuntSpec],
    shunt_steps_t: &[i32],
    n_threads: usize,
) -> Result<Vec<[f64; 2]>, String> {
    if let Some(base) = base_bus_shunts {
        if base.len() != num_buses {
            return Err(format!(
                "base_bus_shunts: expected length {num_buses}, got {}",
                base.len()
            ));
        }
    }
    let n_sh = shunts.len();
    let expected_steps = num_periods
        .checked_mul(n_sh)
        .ok_or_else(|| "shunt_steps_t dimension overflow".to_string())?;
    if shunt_steps_t.len() != expected_steps {
        return Err(format!(
            "shunt_steps_t: expected length {expected_steps} ({num_periods} x {n_sh}), got {}",
            shunt_steps_t.len()
        ));
    }
    for (i, sh) in shunts.iter().enumerate() {
        if sh.bus >= num_buses {
            return Err(format!(
                "shunts[{i}].bus = {} out of range for num_buses={num_buses}",
                sh.bus
            ));
        }
    }

    let total = num_periods
        .checked_mul(num_buses)
        .ok_or_else(|| "bus_period_shunts dimension overflow".to_string())?;
    let mut out = vec![[0.0; 2]; total];
    if num_periods == 0 || num_buses == 0 {
        return Ok(out);
    }

    let threads = if total >= 8192 {
        resolve_threads(n_threads, num_periods)
    } else {
        1
    };

    let fill = |t_start: usize, t_count: usize, dst: &mut [[f64; 2]]| {
        for local_t in 0..t_count {
            let t = t_start + local_t;
            let row = &mut dst[local_t * num_buses..(local_t + 1) * num_buses];
            if let Some(base) = base_bus_shunts {
                row.copy_from_slice(base);
            }
            let steps = &shunt_steps_t[t * n_sh..(t + 1) * n_sh];
            for (s_idx, sh) in shunts.iter().enumerate() {
                let (gs, bs) = sh.admittance_at(steps[s_idx]);
                row[sh.bus][0] += gs;
                row[sh.bus][1] += bs;
            }
        }
    };

    if threads <= 1 {
        fill(0, num_periods, &mut out);
    } else {
        let p_chunk = num_periods.div_ceil(threads).max(1);
        thread::scope(|scope| {
            let mut rest = out.as_mut_slice();
            let mut t_start = 0usize;
            while t_start < num_periods {
                let t_count = p_chunk.min(num_periods - t_start);
                let (chunk, next) = rest.split_at_mut(t_count * num_buses);
                rest = next;
                let ts = t_start;
                scope.spawn(move || fill(ts, t_count, chunk));
                t_start += t_count;
            }
        });
    }
    Ok(out)
}

/// Recompute exact C3 asymmetric pi-model admittance rows (`recompute_admittance_c3`) across
/// all `T` periods in parallel for the specified transformers, starting from `base_lines`.
///
/// - `base_lines`: `[M][9]` baseline branch admittance rows
/// - `transformers`: `[n_xfr]` transformer specs referencing branch indices `0..M`
/// - `xfr_tau_t`: `[T * n_xfr]` period-major tap ratios
/// - `xfr_phi_t`: `[T * n_xfr]` period-major phase shifts (rad)
/// - `xfr_active_t`: optional `[T * n_xfr]` binary on/off mask (`0` zeroes admittance entries while keeping `rate_sq`)
/// - Returns `[T * M][9]` period-major updated admittance rows.
#[allow(clippy::too_many_arguments)]
pub fn recompute_multi_period_admittance_c3(
    num_periods: usize,
    base_lines: &[[f64; 9]],
    transformers: &[C3TransformerSpec],
    xfr_tau_t: &[f64],
    xfr_phi_t: &[f64],
    xfr_active_t: Option<&[u8]>,
    n_threads: usize,
) -> Result<Vec<[f64; 9]>, String> {
    let m = base_lines.len();
    let n_xfr = transformers.len();
    let expected_xfr = num_periods
        .checked_mul(n_xfr)
        .ok_or_else(|| "transformer state dimension overflow".to_string())?;
    if xfr_tau_t.len() != expected_xfr {
        return Err(format!(
            "xfr_tau_t: expected length {expected_xfr}, got {}",
            xfr_tau_t.len()
        ));
    }
    if xfr_phi_t.len() != expected_xfr {
        return Err(format!(
            "xfr_phi_t: expected length {expected_xfr}, got {}",
            xfr_phi_t.len()
        ));
    }
    if let Some(act) = xfr_active_t {
        if act.len() != expected_xfr {
            return Err(format!(
                "xfr_active_t: expected length {expected_xfr}, got {}",
                act.len()
            ));
        }
    }
    for (i, xf) in transformers.iter().enumerate() {
        if xf.branch >= m {
            return Err(format!(
                "transformers[{i}].branch = {} out of range for num_branches={m}",
                xf.branch
            ));
        }
    }

    let total = num_periods
        .checked_mul(m)
        .ok_or_else(|| "out_lines dimension overflow".to_string())?;
    let mut out = vec![[0.0; 9]; total];
    if num_periods == 0 || m == 0 {
        return Ok(out);
    }

    let threads = if total >= 4096 {
        resolve_threads(n_threads, num_periods)
    } else {
        1
    };

    let fill = |t_start: usize, t_count: usize, dst: &mut [[f64; 9]]| {
        for local_t in 0..t_count {
            let t = t_start + local_t;
            let row = &mut dst[local_t * m..(local_t + 1) * m];
            row.copy_from_slice(base_lines);
            let taus = &xfr_tau_t[t * n_xfr..(t + 1) * n_xfr];
            let phis = &xfr_phi_t[t * n_xfr..(t + 1) * n_xfr];
            let act_t = xfr_active_t.map(|a| &a[t * n_xfr..(t + 1) * n_xfr]);
            for (x_idx, xf) in transformers.iter().enumerate() {
                if let Some(act) = act_t {
                    if act[x_idx] == 0 {
                        row[xf.branch] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, xf.rate_sq];
                        continue;
                    }
                }
                row[xf.branch] = xf.recompute_admittance(taus[x_idx], phis[x_idx]);
            }
        }
    };

    if threads <= 1 {
        fill(0, num_periods, &mut out);
    } else {
        let p_chunk = num_periods.div_ceil(threads).max(1);
        thread::scope(|scope| {
            let mut rest = out.as_mut_slice();
            let mut t_start = 0usize;
            while t_start < num_periods {
                let t_count = p_chunk.min(num_periods - t_start);
                let (chunk, next) = rest.split_at_mut(t_count * m);
                rest = next;
                let ts = t_start;
                scope.spawn(move || fill(ts, t_count, chunk));
                t_start += t_count;
            }
        });
    }

    Ok(out)
}

/// Control device family for unified multi-period discrete candidate ranking.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
#[repr(u8)]
pub enum DiscreteControlKind {
    ShuntStep = 0,
    TransformerTap = 1,
    TransformerPhase = 2,
}

/// Ranked candidate discrete/bounded move in period `period`.
///
/// `predicted_delta_cost = sensitivity * delta` ($). Negative values indicate predicted
/// cost reduction (C3 market surplus improvement).
#[derive(Copy, Clone, Debug)]
pub struct MultiPeriodMoveCandidate {
    /// Time period index `0..T`.
    pub period: usize,
    /// Control kind (`ShuntStep`, `TransformerTap`, `TransformerPhase`).
    pub kind: DiscreteControlKind,
    /// Index into `shunts` (for `ShuntStep`) or `transformers` (for `TransformerTap`/`TransformerPhase`).
    pub device_idx: usize,
    /// Network element index (`bus` for `ShuntStep`, `branch` for `TransformerTap`/`TransformerPhase`).
    pub element_idx: usize,
    /// Current control setting (integer step as `f64`, tap ratio pu, or phase shift rad).
    pub current_value: f64,
    /// Proposed target control setting (strictly within C3 bounds and discrete lattice if stepped).
    pub target_value: f64,
    /// Signed change `target_value - current_value`.
    pub delta: f64,
    /// Exact KKT Envelope Theorem sensitivity `dJ*/du` (`$/step`, `$/pu`, or `$/rad`).
    pub sensitivity: f64,
    /// First-order predicted cost change `sensitivity * delta` ($; `< 0` improves objective).
    pub predicted_delta_cost: f64,
}

#[inline]
fn cmp_move_candidate(a: &MultiPeriodMoveCandidate, b: &MultiPeriodMoveCandidate) -> Ordering {
    a.predicted_delta_cost
        .total_cmp(&b.predicted_delta_cost)
        .then_with(|| a.period.cmp(&b.period))
        .then_with(|| a.kind.cmp(&b.kind))
        .then_with(|| a.device_idx.cmp(&b.device_idx))
}

/// Step a scalar control `cur` on `[lo, hi]` in descent direction `dir` (`+1` or `-1`).
///
/// - When `lattice_step > 0.0`: advances by `max_lattice_steps` uniform lattice steps strictly
///   in direction `dir` and clamps onto `[lo, hi]`.
/// - When `lattice_step <= 0.0`: advances continuously by `cont_step` and clamps onto `[lo, hi]`.
#[inline]
fn step_scalar_control(
    cur: f64,
    lo: f64,
    hi: f64,
    lattice_step: f64,
    max_lattice_steps: u32,
    cont_step: f64,
    dir: f64,
) -> Option<f64> {
    if !(cur.is_finite() && lo.is_finite() && hi.is_finite()) || hi <= lo + 1e-12 || dir == 0.0 {
        return None;
    }
    let cur_c = cur.clamp(lo, hi);
    let target = if lattice_step > 0.0 {
        let steps = f64::from(max_lattice_steps.max(1));
        let pos = (cur_c - lo) / lattice_step;
        let k_next = if dir > 0.0 {
            (pos + 1e-9).floor() + steps
        } else {
            (pos - 1e-9).ceil() - steps
        };
        (lo + k_next * lattice_step).clamp(lo, hi)
    } else {
        if !(cont_step > 0.0 && cont_step.is_finite()) {
            return None;
        }
        (cur_c + dir * cont_step).clamp(lo, hi)
    };
    let delta = target - cur_c;
    if delta * dir <= 1e-12 {
        None
    } else {
        Some(target)
    }
}

/// Configuration for multi-period C3 discrete candidate generation and greedy batch selection.
#[derive(Copy, Clone, Debug)]
pub struct C3DiscreteControlConfig {
    /// Minimum predicted cost reduction (`-predicted_delta_cost >= min_predicted_gain`, $).
    pub min_predicted_gain: f64,
    /// Maximum integer step change per shunt in one round (`>= 1`).
    pub max_shunt_step_delta: i32,
    /// Continuous tap step size (pu) when `tau_step <= 0.0`.
    pub cont_tap_step: f64,
    /// Maximum discrete OLTC lattice steps per round when `tau_step > 0.0`.
    pub max_tap_lattice_steps: u32,
    /// Continuous phase-shifter step size (rad) when `phi_step <= 0.0`.
    pub cont_phi_step: f64,
    /// Maximum discrete PST lattice steps per round when `phi_step > 0.0`.
    pub max_phi_lattice_steps: u32,
    /// Global Top-K cap across all periods (`0` = return all passing candidates).
    pub top_k_global: usize,
    /// Per-period Top-K cap (`0` = unlimited per period).
    pub top_k_per_period: usize,
    /// Max number of shunts moved on the same bus in one greedy batch (`0` = unlimited).
    pub max_shunts_per_bus: usize,
    /// Max absolute bus susceptance change `|delta_bs|` (pu) on a single bus per greedy batch (`0.0` = unlimited).
    pub max_bus_delta_bs: f64,
    /// Scale continuous `tau`/`phi` steps proportionally to `|grad| / max_grad` within each group.
    pub gradient_scaled_continuous_steps: bool,
    /// Enable controllable shunt moves.
    pub enable_shunts: bool,
    /// Enable transformer tap ratio moves.
    pub enable_taps: bool,
    /// Enable transformer phase-shifter moves.
    pub enable_phases: bool,
    /// Worker threads (`0` = auto).
    pub n_threads: usize,
}

impl Default for C3DiscreteControlConfig {
    fn default() -> Self {
        Self {
            min_predicted_gain: 1e-2,
            max_shunt_step_delta: 1,
            cont_tap_step: 0.01,
            max_tap_lattice_steps: 1,
            cont_phi_step: 0.02,
            max_phi_lattice_steps: 1,
            top_k_global: 0,
            top_k_per_period: 0,
            max_shunts_per_bus: 0,
            max_bus_delta_bs: 0.0,
            gradient_scaled_continuous_steps: false,
            enable_shunts: true,
            enable_taps: true,
            enable_phases: true,
            n_threads: 0,
        }
    }
}

/// Evaluate exact sensitivities ONLY on controllable C3 shunts & transformers across all `T`
/// periods in parallel and return the globally ranked Top-K highest-impact moves.
///
/// Unlike full-network sensitivity scans, this avoids trigonometric evaluations on non-transformer
/// AC lines (typically 85-98% of branches on utility-scale 6k-23k bus grids).
#[allow(clippy::too_many_arguments)]
pub fn rank_multi_period_c3_moves(
    num_periods: usize,
    num_buses: usize,
    ends: &[[usize; 2]],
    lines: PeriodSlice<'_, [f64; 9]>,
    bus_sol: &[[f64; 6]],
    thermal_sol: &[[f64; 2]],
    cost_scales: &[f64],
    shunts: &[C3ShuntSpec],
    shunt_steps_t: &[i32],
    transformers: &[C3TransformerSpec],
    xfr_tau_t: &[f64],
    xfr_phi_t: &[f64],
    xfr_active_t: Option<&[u8]>,
    cfg: &C3DiscreteControlConfig,
) -> Result<Vec<MultiPeriodMoveCandidate>, String> {
    let m = ends.len();
    let n_sh = shunts.len();
    let n_xfr = transformers.len();

    if num_periods == 0 || num_buses == 0 || (n_sh == 0 && n_xfr == 0) {
        return Ok(Vec::new());
    }

    lines.validate(num_periods, m, "lines")?;
    let expected_bus = num_periods
        .checked_mul(num_buses)
        .ok_or_else(|| "bus_sol dimension overflow".to_string())?;
    let expected_br = num_periods
        .checked_mul(m)
        .ok_or_else(|| "thermal_sol dimension overflow".to_string())?;
    let expected_sh = num_periods
        .checked_mul(n_sh)
        .ok_or_else(|| "shunt_steps_t dimension overflow".to_string())?;
    let expected_xfr = num_periods
        .checked_mul(n_xfr)
        .ok_or_else(|| "transformer state dimension overflow".to_string())?;

    if bus_sol.len() != expected_bus {
        return Err(format!(
            "bus_sol: expected length {expected_bus}, got {}",
            bus_sol.len()
        ));
    }
    if thermal_sol.len() != expected_br {
        return Err(format!(
            "thermal_sol: expected length {expected_br}, got {}",
            thermal_sol.len()
        ));
    }
    if shunt_steps_t.len() != expected_sh {
        return Err(format!(
            "shunt_steps_t: expected length {expected_sh}, got {}",
            shunt_steps_t.len()
        ));
    }
    if xfr_tau_t.len() != expected_xfr {
        return Err(format!(
            "xfr_tau_t: expected length {expected_xfr}, got {}",
            xfr_tau_t.len()
        ));
    }
    if xfr_phi_t.len() != expected_xfr {
        return Err(format!(
            "xfr_phi_t: expected length {expected_xfr}, got {}",
            xfr_phi_t.len()
        ));
    }
    if let Some(act) = xfr_active_t {
        if act.len() != expected_xfr {
            return Err(format!(
                "xfr_active_t: expected length {expected_xfr}, got {}",
                act.len()
            ));
        }
    }
    if cost_scales.len() != 1 && cost_scales.len() != num_periods {
        return Err(format!(
            "cost_scales: expected length 1 or {num_periods}, got {}",
            cost_scales.len()
        ));
    }
    for (i, &cs) in cost_scales.iter().enumerate() {
        if !(cs > 0.0 && cs.is_finite()) {
            return Err(format!("cost_scales[{i}] must be positive and finite, got {cs}"));
        }
    }
    for (i, sh) in shunts.iter().enumerate() {
        if sh.bus >= num_buses {
            return Err(format!(
                "shunts[{i}].bus = {} out of range for num_buses={num_buses}",
                sh.bus
            ));
        }
    }
    for (i, xf) in transformers.iter().enumerate() {
        if xf.branch >= m {
            return Err(format!(
                "transformers[{i}].branch = {} out of range for num_branches={m}",
                xf.branch
            ));
        }
        let [f, t] = ends[xf.branch];
        if f >= num_buses || t >= num_buses {
            return Err(format!(
                "ends[{}] = [{f}, {t}] out of range for num_buses={num_buses}",
                xf.branch
            ));
        }
    }

    let min_gain = cfg.min_predicted_gain.max(0.0);
    let max_sh_delta = cfg.max_shunt_step_delta.max(1);
    // A single period can never contribute more than min(top_k_per_period, top_k_global) moves!
    let eff_period_cap = match (cfg.top_k_per_period, cfg.top_k_global) {
        (0, 0) => 0,
        (p, 0) => p,
        (0, g) => g,
        (p, g) => p.min(g),
    };
    let est_period_cap = (if cfg.enable_shunts { n_sh } else { 0 })
        + (if cfg.enable_taps { n_xfr } else { 0 })
        + (if cfg.enable_phases { n_xfr } else { 0 });

    let eval_period = |t: usize| -> Vec<MultiPeriodMoveCandidate> {
        let cs = if cost_scales.len() == 1 {
            cost_scales[0]
        } else {
            cost_scales[t]
        };
        let b_sol = &bus_sol[t * num_buses..(t + 1) * num_buses];
        let th_sol = &thermal_sol[t * m..(t + 1) * m];
        let l_t = lines.period(t, m);
        let mut local = Vec::with_capacity(est_period_cap);

        if cfg.enable_shunts && n_sh > 0 {
            let steps_t = &shunt_steps_t[t * n_sh..(t + 1) * n_sh];
            for (s_idx, sh) in shunts.iter().enumerate() {
                if !sh.is_controllable() {
                    continue;
                }
                let grad = c3_shunt_step_sensitivity(sh, b_sol[sh.bus], cs);
                if !grad.is_finite() || grad == 0.0 {
                    continue;
                }
                let cur = sh.clamp_step(steps_t[s_idx]);
                let dir: i32 = if grad > 0.0 { -1 } else { 1 };
                let target = sh.clamp_step(cur.saturating_add(dir.saturating_mul(max_sh_delta)));
                let delta_i = target - cur;
                if delta_i == 0 {
                    continue;
                }
                let delta = f64::from(delta_i);
                let pred = grad * delta;
                if pred.is_finite() && -pred >= min_gain {
                    local.push(MultiPeriodMoveCandidate {
                        period: t,
                        kind: DiscreteControlKind::ShuntStep,
                        device_idx: s_idx,
                        element_idx: sh.bus,
                        current_value: f64::from(cur),
                        target_value: f64::from(target),
                        delta,
                        sensitivity: grad,
                        predicted_delta_cost: pred,
                    });
                }
            }
        }

        if (cfg.enable_taps || cfg.enable_phases) && n_xfr > 0 {
            let taus_t = &xfr_tau_t[t * n_xfr..(t + 1) * n_xfr];
            let phis_t = &xfr_phi_t[t * n_xfr..(t + 1) * n_xfr];
            let act_t = xfr_active_t.map(|a| &a[t * n_xfr..(t + 1) * n_xfr]);

            // Optional first pass to compute per-group max gradient for proportional continuous steps.
            let mut tap_grads = if cfg.gradient_scaled_continuous_steps && cfg.enable_taps {
                vec![0.0; n_xfr]
            } else {
                Vec::new()
            };
            let mut phi_grads = if cfg.gradient_scaled_continuous_steps && cfg.enable_phases {
                vec![0.0; n_xfr]
            } else {
                Vec::new()
            };
            let mut max_tap_g = 0.0_f64;
            let mut max_phi_g = 0.0_f64;

            if cfg.gradient_scaled_continuous_steps {
                for (x_idx, xf) in transformers.iter().enumerate() {
                    if let Some(act) = act_t {
                        if act[x_idx] == 0 {
                            continue;
                        }
                    }
                    let want_tap = cfg.enable_taps && xf.is_tap_controllable();
                    let want_phi = cfg.enable_phases && xf.is_phi_controllable();
                    if !want_tap && !want_phi {
                        continue;
                    }
                    let (dt, dp) = branch_tap_phi_sensitivity(
                        ends[xf.branch],
                        l_t[xf.branch],
                        taus_t[x_idx],
                        b_sol,
                        th_sol[xf.branch],
                        cs,
                    );
                    if want_tap && dt.is_finite() {
                        tap_grads[x_idx] = dt;
                        max_tap_g = max_tap_g.max(dt.abs());
                    }
                    if want_phi && dp.is_finite() {
                        phi_grads[x_idx] = dp;
                        max_phi_g = max_phi_g.max(dp.abs());
                    }
                }
            }

            for (x_idx, xf) in transformers.iter().enumerate() {
                if let Some(act) = act_t {
                    if act[x_idx] == 0 {
                        continue;
                    }
                }
                let want_tap = cfg.enable_taps && xf.is_tap_controllable();
                let want_phi = cfg.enable_phases && xf.is_phi_controllable();
                if !want_tap && !want_phi {
                    continue;
                }

                let (dt, dp) = if cfg.gradient_scaled_continuous_steps {
                    (
                        if want_tap { tap_grads[x_idx] } else { 0.0 },
                        if want_phi { phi_grads[x_idx] } else { 0.0 },
                    )
                } else {
                    branch_tap_phi_sensitivity(
                        ends[xf.branch],
                        l_t[xf.branch],
                        taus_t[x_idx],
                        b_sol,
                        th_sol[xf.branch],
                        cs,
                    )
                };

                if want_tap && dt.is_finite() && dt != 0.0 {
                    let cur = taus_t[x_idx].clamp(xf.tau_min, xf.tau_max);
                    let dir = if dt > 0.0 { -1.0 } else { 1.0 };
                    let step_sz = if cfg.gradient_scaled_continuous_steps && max_tap_g > 0.0 {
                        cfg.cont_tap_step * (dt.abs() / max_tap_g).clamp(0.1, 1.0)
                    } else {
                        cfg.cont_tap_step
                    };
                    if let Some(target) = step_scalar_control(
                        cur,
                        xf.tau_min,
                        xf.tau_max,
                        xf.tau_step,
                        cfg.max_tap_lattice_steps,
                        step_sz,
                        dir,
                    ) {
                        let delta = target - cur;
                        let pred = dt * delta;
                        if pred.is_finite() && -pred >= min_gain {
                            local.push(MultiPeriodMoveCandidate {
                                period: t,
                                kind: DiscreteControlKind::TransformerTap,
                                device_idx: x_idx,
                                element_idx: xf.branch,
                                current_value: cur,
                                target_value: target,
                                delta,
                                sensitivity: dt,
                                predicted_delta_cost: pred,
                            });
                        }
                    }
                }

                if want_phi && dp.is_finite() && dp != 0.0 {
                    let cur = phis_t[x_idx].clamp(xf.phi_min, xf.phi_max);
                    let dir = if dp > 0.0 { -1.0 } else { 1.0 };
                    let step_sz = if cfg.gradient_scaled_continuous_steps && max_phi_g > 0.0 {
                        cfg.cont_phi_step * (dp.abs() / max_phi_g).clamp(0.1, 1.0)
                    } else {
                        cfg.cont_phi_step
                    };
                    if let Some(target) = step_scalar_control(
                        cur,
                        xf.phi_min,
                        xf.phi_max,
                        xf.phi_step,
                        cfg.max_phi_lattice_steps,
                        step_sz,
                        dir,
                    ) {
                        let delta = target - cur;
                        let pred = dp * delta;
                        if pred.is_finite() && -pred >= min_gain {
                            local.push(MultiPeriodMoveCandidate {
                                period: t,
                                kind: DiscreteControlKind::TransformerPhase,
                                device_idx: x_idx,
                                element_idx: xf.branch,
                                current_value: cur,
                                target_value: target,
                                delta,
                                sensitivity: dp,
                                predicted_delta_cost: pred,
                            });
                        }
                    }
                }
            }
        }

        if eff_period_cap > 0 && local.len() > eff_period_cap {
            local.select_nth_unstable_by(eff_period_cap, cmp_move_candidate);
            local.truncate(eff_period_cap);
        }
        local
    };

    let work = num_periods * (n_sh + n_xfr);
    let threads = if work >= 1024 {
        resolve_threads(cfg.n_threads, num_periods)
    } else {
        1
    };

    let mut all_moves = if threads <= 1 {
        let mut out = Vec::new();
        for t in 0..num_periods {
            out.extend(eval_period(t));
        }
        out
    } else {
        let p_chunk = num_periods.div_ceil(threads).max(1);
        let mut per_thread: Vec<Vec<MultiPeriodMoveCandidate>> = vec![Vec::new(); threads];
        thread::scope(|scope| {
            let mut rest = per_thread.as_mut_slice();
            let mut t_start = 0usize;
            while t_start < num_periods && !rest.is_empty() {
                let t_count = p_chunk.min(num_periods - t_start);
                let (slot, next) = rest.split_at_mut(1);
                rest = next;
                let dst = &mut slot[0];
                let ts = t_start;
                scope.spawn(move || {
                    for t in ts..ts + t_count {
                        dst.extend(eval_period(t));
                    }
                });
                t_start += t_count;
            }
        });
        let total_len: usize = per_thread.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total_len);
        for chunk in per_thread {
            out.extend(chunk);
        }
        out
    };

    if cfg.top_k_global > 0 && all_moves.len() > cfg.top_k_global {
        let k = cfg.top_k_global;
        all_moves.select_nth_unstable_by(k, cmp_move_candidate);
        all_moves.truncate(k);
    }
    all_moves.sort_by(cmp_move_candidate);
    Ok(all_moves)
}

/// Result of multi-period elastic Q-mismatch shunt jump projection.
#[derive(Clone, Debug)]
pub struct C3ShuntJumpReport {
    /// Updated period-major integer shunt steps `[T * n_sh]`.
    pub new_shunt_steps: Vec<i32>,
    /// Total number of shunt-period entries modified.
    pub n_moved: usize,
    /// Per-period count of shunt entries modified (`[T]`).
    pub per_period_moved: Vec<usize>,
}

/// Conflict-free multi-period shunt jump projection from elastic bus reactive mismatch `bus_q_mismatch`.
///
/// When multiple controllable shunts share a bus `b` in period `t`, they are projected greedily
/// in descending `|bs_step|` order while updating the remaining reactive mismatch on bus `b`,
/// preventing multi-shunt overshoot.
///
/// Sign convention matches `run_c3_benchmark.py`:
/// `delta_step = round(remaining_q_mis / (bs_step * max(vm^2, 0.5)))`.
#[allow(clippy::too_many_arguments)]
pub fn project_c3_shunts_from_q_mismatch(
    num_periods: usize,
    num_buses: usize,
    bus_sol: &[[f64; 6]],
    bus_q_mismatch: &[f64],
    shunts: &[C3ShuntSpec],
    shunt_steps_t: &[i32],
    q_mismatch_tol: f64,
    n_threads: usize,
) -> Result<C3ShuntJumpReport, String> {
    let n_sh = shunts.len();
    let expected_bus = num_periods
        .checked_mul(num_buses)
        .ok_or_else(|| "bus dimension overflow".to_string())?;
    let expected_sh = num_periods
        .checked_mul(n_sh)
        .ok_or_else(|| "shunt dimension overflow".to_string())?;
    if bus_sol.len() != expected_bus {
        return Err(format!(
            "bus_sol: expected length {expected_bus}, got {}",
            bus_sol.len()
        ));
    }
    if bus_q_mismatch.len() != expected_bus {
        return Err(format!(
            "bus_q_mismatch: expected length {expected_bus}, got {}",
            bus_q_mismatch.len()
        ));
    }
    if shunt_steps_t.len() != expected_sh {
        return Err(format!(
            "shunt_steps_t: expected length {expected_sh}, got {}",
            shunt_steps_t.len()
        ));
    }
    for (i, sh) in shunts.iter().enumerate() {
        if sh.bus >= num_buses {
            return Err(format!(
                "shunts[{i}].bus = {} out of range for num_buses={num_buses}",
                sh.bus
            ));
        }
    }

    let mut new_steps = shunt_steps_t.to_vec();
    let mut per_period_moved = vec![0usize; num_periods];
    if num_periods == 0 || n_sh == 0 {
        return Ok(C3ShuntJumpReport {
            new_shunt_steps: new_steps,
            n_moved: 0,
            per_period_moved,
        });
    }

    // Group controllable shunts by bus and sort each bus's shunts by descending |bs_step|.
    let mut by_bus: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, sh) in shunts.iter().enumerate() {
        if sh.step_ub > sh.step_lb && sh.bs_step.abs() > 1e-12 {
            by_bus.entry(sh.bus).or_default().push(i);
        }
    }
    let mut bus_groups: Vec<(usize, Vec<usize>)> = by_bus.into_iter().collect();
    bus_groups.sort_unstable_by_key(|(b, _)| *b);
    for (_, list) in &mut bus_groups {
        list.sort_by(|&a, &b| {
            shunts[b]
                .bs_step
                .abs()
                .total_cmp(&shunts[a].bs_step.abs())
                .then_with(|| a.cmp(&b))
        });
    }

    let tol = q_mismatch_tol.max(0.0);
    let project_chunk =
        |t_start: usize, t_count: usize, steps_out: &mut [i32], moved_out: &mut [usize]| {
            for local_t in 0..t_count {
                let t = t_start + local_t;
                let b_sol = &bus_sol[t * num_buses..(t + 1) * num_buses];
                let qm_t = &bus_q_mismatch[t * num_buses..(t + 1) * num_buses];
                let st_t = &mut steps_out[local_t * n_sh..(local_t + 1) * n_sh];
                let mut moved = 0usize;

                for (bus, sh_list) in &bus_groups {
                    let mut rem_qm = qm_t[*bus];
                    if !rem_qm.is_finite() || rem_qm.abs() <= tol {
                        continue;
                    }
                    let vm = b_sol[*bus][0];
                    let v2 = (vm * vm).max(0.5);
                    for &s_idx in sh_list {
                        if rem_qm.abs() <= tol {
                            break;
                        }
                        let sh = &shunts[s_idx];
                        let cur = sh.clamp_step(st_t[s_idx]);
                        let q_per_step = sh.bs_step * v2;
                        let delta_f = (rem_qm / q_per_step).round();
                        if !delta_f.is_finite() {
                            continue;
                        }
                        let target_f = (f64::from(cur) + delta_f)
                            .clamp(f64::from(sh.step_lb), f64::from(sh.step_ub));
                        let nxt = sh.clamp_step(target_f as i32);
                        if nxt != cur {
                            let applied = nxt - cur;
                            st_t[s_idx] = nxt;
                            rem_qm -= f64::from(applied) * q_per_step;
                            moved += 1;
                        }
                    }
                }
                moved_out[local_t] = moved;
            }
        };

    let threads = if num_periods * n_sh >= 2048 {
        resolve_threads(n_threads, num_periods)
    } else {
        1
    };

    if threads <= 1 {
        project_chunk(0, num_periods, &mut new_steps, &mut per_period_moved);
    } else {
        let p_chunk = num_periods.div_ceil(threads).max(1);
        thread::scope(|scope| {
            let mut st_rest = new_steps.as_mut_slice();
            let mut mv_rest = per_period_moved.as_mut_slice();
            let mut t_start = 0usize;
            while t_start < num_periods {
                let t_count = p_chunk.min(num_periods - t_start);
                let (st_c, next_st) = st_rest.split_at_mut(t_count * n_sh);
                let (mv_c, next_mv) = mv_rest.split_at_mut(t_count);
                st_rest = next_st;
                mv_rest = next_mv;
                let ts = t_start;
                scope.spawn(move || project_chunk(ts, t_count, st_c, mv_c));
                t_start += t_count;
            }
        });
    }

    let n_moved: usize = per_period_moved.iter().sum();
    Ok(C3ShuntJumpReport {
        new_shunt_steps: new_steps,
        n_moved,
        per_period_moved,
    })
}

/// Output of a multi-period greedy batch discrete step proposal.
#[derive(Clone, Debug)]
pub struct C3BatchStepProposal {
    /// Proposed period-major integer shunt steps `[T * n_sh]`.
    pub new_shunt_steps: Vec<i32>,
    /// Proposed period-major transformer tap ratios `[T * n_xfr]`.
    pub new_xfr_tau: Vec<f64>,
    /// Proposed period-major transformer phase shifts (rad) `[T * n_xfr]`.
    pub new_xfr_phi: Vec<f64>,
    /// Applied moves in descending predicted gain order.
    pub applied_moves: Vec<MultiPeriodMoveCandidate>,
    /// Sum of `predicted_delta_cost` across all applied moves ($; negative = improvement).
    pub total_predicted_delta_cost: f64,
    /// Per-period sum of `predicted_delta_cost` (`[T]`).
    pub per_period_predicted_delta_cost: Vec<f64>,
    pub n_shunt_moves: usize,
    pub n_tap_moves: usize,
    pub n_phase_moves: usize,
}

/// Apply ranked candidate moves greedily onto the current multi-period C3 control state,
/// enforcing per-bus shunt guardrails (`max_shunts_per_bus`, `max_bus_delta_bs`), per-period caps,
/// and strict C3 box/lattice bounds.
pub fn apply_c3_greedy_moves(
    num_periods: usize,
    shunts: &[C3ShuntSpec],
    shunt_steps_t: &[i32],
    transformers: &[C3TransformerSpec],
    xfr_tau_t: &[f64],
    xfr_phi_t: &[f64],
    ranked_moves: &[MultiPeriodMoveCandidate],
    cfg: &C3DiscreteControlConfig,
) -> Result<C3BatchStepProposal, String> {
    let n_sh = shunts.len();
    let n_xfr = transformers.len();
    let expected_sh = num_periods
        .checked_mul(n_sh)
        .ok_or_else(|| "shunt_steps_t dimension overflow".to_string())?;
    let expected_xfr = num_periods
        .checked_mul(n_xfr)
        .ok_or_else(|| "transformer state dimension overflow".to_string())?;
    if shunt_steps_t.len() != expected_sh {
        return Err(format!(
            "shunt_steps_t: expected length {expected_sh}, got {}",
            shunt_steps_t.len()
        ));
    }
    if xfr_tau_t.len() != expected_xfr {
        return Err(format!(
            "xfr_tau_t: expected length {expected_xfr}, got {}",
            xfr_tau_t.len()
        ));
    }
    if xfr_phi_t.len() != expected_xfr {
        return Err(format!(
            "xfr_phi_t: expected length {expected_xfr}, got {}",
            xfr_phi_t.len()
        ));
    }

    let mut new_shunt_steps = shunt_steps_t.to_vec();
    let mut new_xfr_tau = xfr_tau_t.to_vec();
    let mut new_xfr_phi = xfr_phi_t.to_vec();
    let mut per_period_pred = vec![0.0; num_periods];
    let mut per_period_count = vec![0usize; num_periods];
    let mut applied_moves = Vec::new();
    let mut n_shunt_moves = 0usize;
    let mut n_tap_moves = 0usize;
    let mut n_phase_moves = 0usize;

    // Track per-(period, bus) shunt guardrails (only when configured) and deduplicate controls via flat bit-vectors.
    let use_bus_guard = cfg.max_shunts_per_bus > 0 || cfg.max_bus_delta_bs > 0.0;
    let mut bus_shunt_used: HashMap<(usize, usize), (usize, f64)> = HashMap::new();
    let mut touched_shunt = vec![false; expected_sh];
    let mut touched_tap = vec![false; expected_xfr];
    let mut touched_phi = vec![false; expected_xfr];

    for &mv in ranked_moves {
        if mv.period >= num_periods || !(mv.predicted_delta_cost < 0.0) {
            continue;
        }
        if cfg.top_k_global > 0 && applied_moves.len() >= cfg.top_k_global {
            break;
        }
        if cfg.top_k_per_period > 0 && per_period_count[mv.period] >= cfg.top_k_per_period {
            continue;
        }

        match mv.kind {
            DiscreteControlKind::ShuntStep => {
                if mv.device_idx >= n_sh {
                    continue;
                }
                let idx = mv.period * n_sh + mv.device_idx;
                if touched_shunt[idx] {
                    continue;
                }
                let sh = &shunts[mv.device_idx];
                let target_i = sh.clamp_step(mv.target_value.round() as i32);
                let cur_i = sh.clamp_step(new_shunt_steps[idx]);
                if target_i == cur_i {
                    continue;
                }
                if use_bus_guard {
                    let dbs = sh.bs_step * f64::from(target_i - cur_i);
                    let entry = bus_shunt_used
                        .entry((mv.period, sh.bus))
                        .or_insert((0usize, 0.0_f64));
                    if cfg.max_shunts_per_bus > 0 && entry.0 >= cfg.max_shunts_per_bus {
                        continue;
                    }
                    if cfg.max_bus_delta_bs > 0.0
                        && (entry.1 + dbs).abs() > cfg.max_bus_delta_bs + 1e-12
                    {
                        continue;
                    }
                    entry.0 += 1;
                    entry.1 += dbs;
                }
                touched_shunt[idx] = true;
                new_shunt_steps[idx] = target_i;
                n_shunt_moves += 1;
            }
            DiscreteControlKind::TransformerTap => {
                if mv.device_idx >= n_xfr {
                    continue;
                }
                let idx = mv.period * n_xfr + mv.device_idx;
                if touched_tap[idx] {
                    continue;
                }
                let xf = &transformers[mv.device_idx];
                let target = xf.snap_tap(mv.target_value);
                if (target - new_xfr_tau[idx]).abs() <= 1e-12 {
                    continue;
                }
                touched_tap[idx] = true;
                new_xfr_tau[idx] = target;
                n_tap_moves += 1;
            }
            DiscreteControlKind::TransformerPhase => {
                if mv.device_idx >= n_xfr {
                    continue;
                }
                let idx = mv.period * n_xfr + mv.device_idx;
                if touched_phi[idx] {
                    continue;
                }
                let xf = &transformers[mv.device_idx];
                let target = xf.snap_phi(mv.target_value);
                if (target - new_xfr_phi[idx]).abs() <= 1e-12 {
                    continue;
                }
                touched_phi[idx] = true;
                new_xfr_phi[idx] = target;
                n_phase_moves += 1;
            }
        }

        per_period_pred[mv.period] += mv.predicted_delta_cost;
        per_period_count[mv.period] += 1;
        applied_moves.push(mv);
    }

    let total_predicted_delta_cost: f64 = per_period_pred.iter().sum();
    Ok(C3BatchStepProposal {
        new_shunt_steps,
        new_xfr_tau,
        new_xfr_phi,
        applied_moves,
        total_predicted_delta_cost,
        per_period_predicted_delta_cost: per_period_pred,
        n_shunt_moves,
        n_tap_moves,
        n_phase_moves,
    })
}

/// One-shot parallel sensitivity evaluation + Top-K ranking + conflict-aware greedy batch selection.
#[allow(clippy::too_many_arguments)]
pub fn select_c3_greedy_batch_steps(
    num_periods: usize,
    num_buses: usize,
    ends: &[[usize; 2]],
    lines: PeriodSlice<'_, [f64; 9]>,
    bus_sol: &[[f64; 6]],
    thermal_sol: &[[f64; 2]],
    cost_scales: &[f64],
    shunts: &[C3ShuntSpec],
    shunt_steps_t: &[i32],
    transformers: &[C3TransformerSpec],
    xfr_tau_t: &[f64],
    xfr_phi_t: &[f64],
    xfr_active_t: Option<&[u8]>,
    cfg: &C3DiscreteControlConfig,
) -> Result<C3BatchStepProposal, String> {
    let n_sh = shunts.len();
    let n_xfr = transformers.len();
    let m = ends.len();

    // Fast parallel decoupled path: when `top_k_global == 0`, each period's greedy selection
    // is completely independent, avoiding merging & sorting O(T * (n_sh + 2*n_xfr)) candidates!
    if cfg.top_k_global == 0 && num_periods > 1 {
        lines.validate(num_periods, m, "lines")?;
        let expected_bus = num_periods
            .checked_mul(num_buses)
            .ok_or_else(|| "bus_sol dimension overflow".to_string())?;
        let expected_br = num_periods
            .checked_mul(m)
            .ok_or_else(|| "thermal_sol dimension overflow".to_string())?;
        let expected_sh = num_periods
            .checked_mul(n_sh)
            .ok_or_else(|| "shunt_steps_t dimension overflow".to_string())?;
        let expected_xfr = num_periods
            .checked_mul(n_xfr)
            .ok_or_else(|| "transformer state dimension overflow".to_string())?;
        if bus_sol.len() != expected_bus
            || thermal_sol.len() != expected_br
            || shunt_steps_t.len() != expected_sh
            || xfr_tau_t.len() != expected_xfr
            || xfr_phi_t.len() != expected_xfr
        {
            return Err("dimension mismatch in select_c3_greedy_batch_steps".to_string());
        }
        if let Some(act) = xfr_active_t {
            if act.len() != expected_xfr {
                return Err("xfr_active_t dimension mismatch".to_string());
            }
        }
        if cost_scales.len() != 1 && cost_scales.len() != num_periods {
            return Err("cost_scales length mismatch".to_string());
        }

        let mut new_shunt_steps = shunt_steps_t.to_vec();
        let mut new_xfr_tau = xfr_tau_t.to_vec();
        let mut new_xfr_phi = xfr_phi_t.to_vec();
        let mut per_period_pred = vec![0.0_f64; num_periods];
        let mut per_period_moves: Vec<Vec<MultiPeriodMoveCandidate>> =
            vec![Vec::new(); num_periods];
        let mut per_period_counts = vec![[0usize; 3]; num_periods];

        let mut single_cfg = *cfg;
        single_cfg.n_threads = 1;
        let use_bus_guard = cfg.max_shunts_per_bus > 0 || cfg.max_bus_delta_bs > 0.0;
        let mut rank_cfg = single_cfg;
        if use_bus_guard {
            rank_cfg.top_k_per_period = 0;
        }

        let threads = resolve_threads(cfg.n_threads, num_periods);
        let p_chunk = num_periods.div_ceil(threads).max(1);
        let mut first_err: Option<String> = None;
        let mut err_slots: Vec<Option<String>> = vec![None; threads];

        thread::scope(|scope| {
            let mut sh_rest = new_shunt_steps.as_mut_slice();
            let mut tau_rest = new_xfr_tau.as_mut_slice();
            let mut phi_rest = new_xfr_phi.as_mut_slice();
            let mut pred_rest = per_period_pred.as_mut_slice();
            let mut mv_rest = per_period_moves.as_mut_slice();
            let mut cnt_rest = per_period_counts.as_mut_slice();
            let mut err_rest = err_slots.as_mut_slice();

            let mut t_start = 0usize;
            while t_start < num_periods && !err_rest.is_empty() {
                let t_count = p_chunk.min(num_periods - t_start);
                let (sh_c, next_sh) = sh_rest.split_at_mut(t_count * n_sh);
                let (tau_c, next_tau) = tau_rest.split_at_mut(t_count * n_xfr);
                let (phi_c, next_phi) = phi_rest.split_at_mut(t_count * n_xfr);
                let (pred_c, next_pred) = pred_rest.split_at_mut(t_count);
                let (mv_c, next_mv) = mv_rest.split_at_mut(t_count);
                let (cnt_c, next_cnt) = cnt_rest.split_at_mut(t_count);
                let (err_slot, next_err) = err_rest.split_at_mut(1);
                sh_rest = next_sh;
                tau_rest = next_tau;
                phi_rest = next_phi;
                pred_rest = next_pred;
                mv_rest = next_mv;
                cnt_rest = next_cnt;
                err_rest = next_err;

                let ts = t_start;
                scope.spawn(move || {
                    for local_t in 0..t_count {
                        let t = ts + local_t;
                        let cs_t = if cost_scales.len() == 1 {
                            cost_scales[0]
                        } else {
                            cost_scales[t]
                        };
                        let act_t = xfr_active_t.map(|a| &a[t * n_xfr..(t + 1) * n_xfr]);
                        let ranked = match rank_multi_period_c3_moves(
                            1,
                            num_buses,
                            ends,
                            PeriodSlice::Shared(lines.period(t, m)),
                            &bus_sol[t * num_buses..(t + 1) * num_buses],
                            &thermal_sol[t * m..(t + 1) * m],
                            &[cs_t],
                            shunts,
                            &shunt_steps_t[t * n_sh..(t + 1) * n_sh],
                            transformers,
                            &xfr_tau_t[t * n_xfr..(t + 1) * n_xfr],
                            &xfr_phi_t[t * n_xfr..(t + 1) * n_xfr],
                            act_t,
                            &rank_cfg,
                        ) {
                            Ok(v) => v,
                            Err(e) => {
                                err_slot[0] = Some(e);
                                return;
                            }
                        };
                        let prop_t = match apply_c3_greedy_moves(
                            1,
                            shunts,
                            &shunt_steps_t[t * n_sh..(t + 1) * n_sh],
                            transformers,
                            &xfr_tau_t[t * n_xfr..(t + 1) * n_xfr],
                            &xfr_phi_t[t * n_xfr..(t + 1) * n_xfr],
                            &ranked,
                            &single_cfg,
                        ) {
                            Ok(p) => p,
                            Err(e) => {
                                err_slot[0] = Some(e);
                                return;
                            }
                        };
                        sh_c[local_t * n_sh..(local_t + 1) * n_sh]
                            .copy_from_slice(&prop_t.new_shunt_steps);
                        tau_c[local_t * n_xfr..(local_t + 1) * n_xfr]
                            .copy_from_slice(&prop_t.new_xfr_tau);
                        phi_c[local_t * n_xfr..(local_t + 1) * n_xfr]
                            .copy_from_slice(&prop_t.new_xfr_phi);
                        pred_c[local_t] = prop_t.total_predicted_delta_cost;
                        cnt_c[local_t] = [
                            prop_t.n_shunt_moves,
                            prop_t.n_tap_moves,
                            prop_t.n_phase_moves,
                        ];
                        let mut fixed_moves = prop_t.applied_moves;
                        for mv in &mut fixed_moves {
                            mv.period = t;
                        }
                        mv_c[local_t] = fixed_moves;
                    }
                });
                t_start += t_count;
            }
        });
        for e in err_slots.into_iter().flatten() {
            first_err.get_or_insert(e);
        }
        if let Some(e) = first_err {
            return Err(e);
        }

        let total_mv: usize = per_period_moves.iter().map(Vec::len).sum();
        let mut applied_moves = Vec::with_capacity(total_mv);
        for v in per_period_moves {
            applied_moves.extend(v);
        }
        applied_moves.sort_by(cmp_move_candidate);
        let n_shunt_moves: usize = per_period_counts.iter().map(|c| c[0]).sum();
        let n_tap_moves: usize = per_period_counts.iter().map(|c| c[1]).sum();
        let n_phase_moves: usize = per_period_counts.iter().map(|c| c[2]).sum();
        let total_predicted_delta_cost: f64 = per_period_pred.iter().sum();

        return Ok(C3BatchStepProposal {
            new_shunt_steps,
            new_xfr_tau,
            new_xfr_phi,
            applied_moves,
            total_predicted_delta_cost,
            per_period_predicted_delta_cost: per_period_pred,
            n_shunt_moves,
            n_tap_moves,
            n_phase_moves,
        });
    }

    // When bus guardrails are active with global Top-K, avoid truncating candidates prematurely before filtering.
    let mut rank_cfg = *cfg;
    if cfg.max_shunts_per_bus > 0 || cfg.max_bus_delta_bs > 0.0 {
        rank_cfg.top_k_global = 0;
        rank_cfg.top_k_per_period = 0;
    }
    let ranked = rank_multi_period_c3_moves(
        num_periods,
        num_buses,
        ends,
        lines,
        bus_sol,
        thermal_sol,
        cost_scales,
        shunts,
        shunt_steps_t,
        transformers,
        xfr_tau_t,
        xfr_phi_t,
        xfr_active_t,
        &rank_cfg,
    )?;
    apply_c3_greedy_moves(
        num_periods,
        shunts,
        shunt_steps_t,
        transformers,
        xfr_tau_t,
        xfr_phi_t,
        &ranked,
        cfg,
    )
}

/// Single-period discrete control state for closed-loop coordinate ascent.
#[derive(Clone, Debug)]
pub struct C3PeriodControlState {
    pub shunt_steps: Vec<i32>,
    pub xfr_tau: Vec<f64>,
    pub xfr_phi: Vec<f64>,
}

/// Primal-dual evaluation returned by an AC-OPF oracle for a candidate period control state.
#[derive(Clone, Debug)]
pub struct C3PeriodEval {
    /// True OPF objective cost (`$` or `$/h`; lower is better).
    pub cost: f64,
    /// Positive cost scaling factor used by the AC-OPF solver.
    pub cost_scale: f64,
    /// Bus primal-dual solution `[N][6]` (`[vm, va, lp, lq, mv, ma]`).
    pub bus_sol: Vec<[f64; 6]>,
    /// Branch thermal multipliers `[M][2]` (`[mu_sf, mu_st]`).
    pub thermal_sol: Vec<[f64; 2]>,
    /// Branch admittances `[M][9]` at which `bus_sol`/`thermal_sol` were solved.
    pub lines: Vec<[f64; 9]>,
    /// Whether the evaluation converged and is AC-feasible.
    pub feasible: bool,
}

/// Configuration for closed-loop greedy / coordinate-ascent discrete control optimization.
#[derive(Copy, Clone, Debug)]
pub struct C3CoordinateAscentConfig {
    /// Maximum outer sensitivity-polish rounds per period. Default: `6`.
    pub max_rounds: usize,
    /// Maximum number of candidate moves attempted in the initial greedy batch of each round. Default: `16`.
    pub max_batch_size: usize,
    /// Maximum number of single-coordinate probes when batch halving fails to improve. Default: `6`.
    pub max_coord_probes: usize,
    /// Minimum strict cost improvement required to accept a trial move ($). Default: `1e-2`.
    pub min_cost_improvement: f64,
    /// Underlying sensitivity & move-generation parameters.
    pub move_cfg: C3DiscreteControlConfig,
}

impl Default for C3CoordinateAscentConfig {
    fn default() -> Self {
        Self {
            max_rounds: 6,
            max_batch_size: 16,
            max_coord_probes: 6,
            min_cost_improvement: 1e-2,
            move_cfg: C3DiscreteControlConfig::default(),
        }
    }
}

/// Summary of closed-loop coordinate ascent on a single period.
#[derive(Clone, Debug)]
pub struct C3CoordinateAscentReport {
    pub base_cost: f64,
    pub final_cost: f64,
    pub cost_reduction: f64,
    pub final_state: C3PeriodControlState,
    pub n_rounds_accepted: usize,
    pub n_evals: usize,
    pub n_shunt_moves: usize,
    pub n_tap_moves: usize,
    pub n_phase_moves: usize,
}

fn apply_single_period_moves(
    base: &C3PeriodControlState,
    shunts: &[C3ShuntSpec],
    transformers: &[C3TransformerSpec],
    moves: &[MultiPeriodMoveCandidate],
    cfg: &C3DiscreteControlConfig,
) -> (C3PeriodControlState, usize, usize, usize) {
    let mut next = base.clone();
    let mut bus_shunt_used: HashMap<usize, (usize, f64)> = HashMap::new();
    let mut n_sh = 0usize;
    let mut n_tap = 0usize;
    let mut n_phi = 0usize;

    for &mv in moves {
        match mv.kind {
            DiscreteControlKind::ShuntStep => {
                if mv.device_idx >= shunts.len() {
                    continue;
                }
                let sh = &shunts[mv.device_idx];
                let target_i = sh.clamp_step(mv.target_value.round() as i32);
                let cur_i = sh.clamp_step(next.shunt_steps[mv.device_idx]);
                if target_i == cur_i {
                    continue;
                }
                let dbs = sh.bs_step * f64::from(target_i - cur_i);
                let entry = bus_shunt_used.entry(sh.bus).or_insert((0, 0.0));
                if cfg.max_shunts_per_bus > 0 && entry.0 >= cfg.max_shunts_per_bus {
                    continue;
                }
                if cfg.max_bus_delta_bs > 0.0
                    && (entry.1 + dbs).abs() > cfg.max_bus_delta_bs + 1e-12
                {
                    continue;
                }
                entry.0 += 1;
                entry.1 += dbs;
                next.shunt_steps[mv.device_idx] = target_i;
                n_sh += 1;
            }
            DiscreteControlKind::TransformerTap => {
                if mv.device_idx >= transformers.len() {
                    continue;
                }
                let target = transformers[mv.device_idx].snap_tap(mv.target_value);
                if (target - next.xfr_tau[mv.device_idx]).abs() <= 1e-12 {
                    continue;
                }
                next.xfr_tau[mv.device_idx] = target;
                n_tap += 1;
            }
            DiscreteControlKind::TransformerPhase => {
                if mv.device_idx >= transformers.len() {
                    continue;
                }
                let target = transformers[mv.device_idx].snap_phi(mv.target_value);
                if (target - next.xfr_phi[mv.device_idx]).abs() <= 1e-12 {
                    continue;
                }
                next.xfr_phi[mv.device_idx] = target;
                n_phi += 1;
            }
        }
    }
    (next, n_sh, n_tap, n_phi)
}

/// Run closed-loop sensitivity-guided greedy batching + coordinate-ascent discrete control polish
/// on one period using a user-supplied AC-OPF evaluation callback `eval_fn`.
///
/// Algorithm per round:
/// 1. Compute exact KKT Envelope Theorem sensitivities on controllable shunts/transformers.
/// 2. Rank feasible improving moves by most-negative `predicted_delta_cost`.
/// 3. Try greedy batch sizes `K, K/2, ..., 1` (backtracking on non-improving/infeasible trials).
/// 4. If all batches fail, probe top `max_coord_probes` individual coordinates (exact coordinate ascent).
/// 5. Stop when no move yields a strict improvement `>= min_cost_improvement`.
#[allow(clippy::too_many_arguments)]
pub fn run_c3_coordinate_ascent<E, Err>(
    num_buses: usize,
    ends: &[[usize; 2]],
    shunts: &[C3ShuntSpec],
    transformers: &[C3TransformerSpec],
    xfr_active: Option<&[u8]>,
    init_state: C3PeriodControlState,
    cfg: &C3CoordinateAscentConfig,
    mut eval_fn: E,
) -> Result<C3CoordinateAscentReport, Err>
where
    E: FnMut(&C3PeriodControlState) -> Result<C3PeriodEval, Err>,
{
    let mut cur_state = C3PeriodControlState {
        shunt_steps: init_state
            .shunt_steps
            .iter()
            .enumerate()
            .map(|(i, &s)| shunts.get(i).map_or(s, |sh| sh.clamp_step(s)))
            .collect(),
        xfr_tau: init_state
            .xfr_tau
            .iter()
            .enumerate()
            .map(|(i, &t)| transformers.get(i).map_or(t, |xf| xf.snap_tap(t)))
            .collect(),
        xfr_phi: init_state
            .xfr_phi
            .iter()
            .enumerate()
            .map(|(i, &p)| transformers.get(i).map_or(p, |xf| xf.snap_phi(p)))
            .collect(),
    };

    let mut cur_eval = eval_fn(&cur_state)?;
    let base_cost = cur_eval.cost;
    let mut n_evals = 1usize;
    let mut n_rounds_accepted = 0usize;
    let mut total_sh_moves = 0usize;
    let mut total_tap_moves = 0usize;
    let mut total_phi_moves = 0usize;

    if !cur_eval.feasible || cfg.max_rounds == 0 {
        return Ok(C3CoordinateAscentReport {
            base_cost,
            final_cost: cur_eval.cost,
            cost_reduction: 0.0,
            final_state: cur_state,
            n_rounds_accepted: 0,
            n_evals,
            n_shunt_moves: 0,
            n_tap_moves: 0,
            n_phase_moves: 0,
        });
    }

    let mut rank_cfg = cfg.move_cfg;
    rank_cfg.n_threads = 1;
    rank_cfg.top_k_global = 0;
    rank_cfg.top_k_per_period = 0;

    for _round in 0..cfg.max_rounds {
        let ranked = match rank_multi_period_c3_moves(
            1,
            num_buses,
            ends,
            PeriodSlice::Shared(&cur_eval.lines),
            &cur_eval.bus_sol,
            &cur_eval.thermal_sol,
            &[cur_eval.cost_scale],
            shunts,
            &cur_state.shunt_steps,
            transformers,
            &cur_state.xfr_tau,
            &cur_state.xfr_phi,
            xfr_active,
            &rank_cfg,
        ) {
            Ok(v) => v,
            Err(_) => break,
        };
        if ranked.is_empty() {
            break;
        }

        let mut accepted = false;
        let mut batch_k = ranked.len().min(cfg.max_batch_size.max(1));
        while batch_k >= 1 {
            let (cand_state, d_sh, d_tap, d_phi) = apply_single_period_moves(
                &cur_state,
                shunts,
                transformers,
                &ranked[..batch_k],
                &cfg.move_cfg,
            );
            if d_sh + d_tap + d_phi > 0 {
                let trial = eval_fn(&cand_state)?;
                n_evals += 1;
                if trial.feasible && trial.cost <= cur_eval.cost - cfg.min_cost_improvement {
                    cur_state = cand_state;
                    cur_eval = trial;
                    n_rounds_accepted += 1;
                    total_sh_moves += d_sh;
                    total_tap_moves += d_tap;
                    total_phi_moves += d_phi;
                    accepted = true;
                    break;
                }
            }
            if batch_k == 1 {
                break;
            }
            batch_k /= 2;
        }

        // Fallback: single-coordinate ascent over the next top candidates (index 0 was already tried when batch_k == 1).
        if !accepted && cfg.max_coord_probes > 1 {
            let limit = ranked.len().min(cfg.max_coord_probes);
            for mv in &ranked[1..limit] {
                let (cand_state, d_sh, d_tap, d_phi) = apply_single_period_moves(
                    &cur_state,
                    shunts,
                    transformers,
                    std::slice::from_ref(mv),
                    &cfg.move_cfg,
                );
                if d_sh + d_tap + d_phi == 0 {
                    continue;
                }
                let trial = eval_fn(&cand_state)?;
                n_evals += 1;
                if trial.feasible && trial.cost <= cur_eval.cost - cfg.min_cost_improvement {
                    cur_state = cand_state;
                    cur_eval = trial;
                    n_rounds_accepted += 1;
                    total_sh_moves += d_sh;
                    total_tap_moves += d_tap;
                    total_phi_moves += d_phi;
                    accepted = true;
                    break;
                }
            }
        }

        if !accepted {
            break;
        }
    }

    let final_cost = cur_eval.cost;
    Ok(C3CoordinateAscentReport {
        base_cost,
        final_cost,
        cost_reduction: base_cost - final_cost,
        final_state: cur_state,
        n_rounds_accepted,
        n_evals,
        n_shunt_moves: total_sh_moves,
        n_tap_moves: total_tap_moves,
        n_phase_moves: total_phi_moves,
    })
}

/// Run closed-loop coordinate ascent across all `T` periods in parallel when periods decouple
/// (e.g., per-period AC-OPF polish with fixed unit commitments).
#[allow(clippy::too_many_arguments)]
pub fn run_multi_period_c3_coordinate_ascent<E, Err>(
    num_periods: usize,
    num_buses: usize,
    ends: &[[usize; 2]],
    shunts: &[C3ShuntSpec],
    transformers: &[C3TransformerSpec],
    xfr_active_t: Option<&[u8]>,
    init_states: Vec<C3PeriodControlState>,
    cfg: &C3CoordinateAscentConfig,
    eval_fn: E,
) -> Result<Vec<C3CoordinateAscentReport>, Err>
where
    E: Fn(usize, &C3PeriodControlState) -> Result<C3PeriodEval, Err> + Sync,
    Err: Send,
{
    assert_eq!(
        init_states.len(),
        num_periods,
        "init_states length must equal num_periods"
    );
    if num_periods == 0 {
        return Ok(Vec::new());
    }
    let n_xfr = transformers.len();
    if let Some(act) = xfr_active_t {
        assert_eq!(
            act.len(),
            num_periods * n_xfr,
            "xfr_active_t length must equal num_periods * transformers.len()"
        );
    }
    let threads = resolve_threads(cfg.move_cfg.n_threads, num_periods);

    if threads <= 1 {
        let mut out = Vec::with_capacity(num_periods);
        for (t, init_state) in init_states.into_iter().enumerate() {
            let act_t = xfr_active_t.map(|a| &a[t * n_xfr..(t + 1) * n_xfr]);
            let rep = run_c3_coordinate_ascent(
                num_buses,
                ends,
                shunts,
                transformers,
                act_t,
                init_state,
                cfg,
                |st| eval_fn(t, st),
            )?;
            out.push(rep);
        }
        return Ok(out);
    }

    let p_chunk = num_periods.div_ceil(threads).max(1);
    let mut slots: Vec<Option<Result<C3CoordinateAscentReport, Err>>> =
        (0..num_periods).map(|_| None).collect();
    let mut init_opts: Vec<Option<C3PeriodControlState>> =
        init_states.into_iter().map(Some).collect();

    thread::scope(|scope| {
        let mut slot_rest = slots.as_mut_slice();
        let mut init_rest = init_opts.as_mut_slice();
        let mut t_start = 0usize;
        while t_start < num_periods {
            let t_count = p_chunk.min(num_periods - t_start);
            let (slot_c, next_slot) = slot_rest.split_at_mut(t_count);
            let (init_c, next_init) = init_rest.split_at_mut(t_count);
            slot_rest = next_slot;
            init_rest = next_init;
            let ts = t_start;
            let eval_ref = &eval_fn;
            scope.spawn(move || {
                for local_t in 0..t_count {
                    let t = ts + local_t;
                    let init_state = init_c[local_t].take().expect("init state present");
                    let act_t = xfr_active_t.map(|a| &a[t * n_xfr..(t + 1) * n_xfr]);
                    let res = run_c3_coordinate_ascent(
                        num_buses,
                        ends,
                        shunts,
                        transformers,
                        act_t,
                        init_state,
                        cfg,
                        |st| eval_ref(t, st),
                    );
                    slot_c[local_t] = Some(res);
                }
            });
            t_start += t_count;
        }
    });

    let mut out = Vec::with_capacity(num_periods);
    for slot in slots {
        out.push(slot.expect("period completed")?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discrete::{
        compute_discrete_sensitivities_ex, OLTC_TAP_MAX, OLTC_TAP_MIN, OLTC_TAP_STEP,
    };
    use crate::sensitivity::{compute_first_order_sensitivity, rank_switch_candidates};
    use native_grid_core::{audit_ac_opf, BranchAdmittance, OpfOptions, OpfSolver};
    use std::time::Instant;

    #[test]
    fn test_c3_shunt_step_sensitivity_and_multi_period_parity() {
        let ends = vec![[0, 1], [1, 2], [0, 2]];
        let base_lines = vec![
            recompute_admittance_c3(
                2.9411764705882355, -11.764705882352942, 0.02,
                0.008, -0.015, 0.005, -0.012,
                1.02, 0.03, 1.5 * 1.5,
            ),
            recompute_admittance_c3(
                1.9607843137254901, -7.8431372549019605, 0.02,
                0.003, -0.007, 0.004, -0.009,
                1.00, 0.0, 1.5 * 1.5,
            ),
            recompute_admittance_c3(
                0.8733624454148472, -6.550218340611354, 0.02,
                0.002, -0.006, 0.001, -0.004,
                0.98, -0.02, 1.5 * 1.5,
            ),
        ];
        let taps = vec![1.02, 1.00, 0.98];
        let shunts = vec![
            C3ShuntSpec {
                bus: 1,
                gs_step: 0.004,
                bs_step: 0.030,
                step_lb: 0,
                step_ub: 4,
            },
            C3ShuntSpec {
                bus: 2,
                gs_step: 0.006,
                bs_step: -0.025,
                step_lb: 0,
                step_ub: 4,
            },
        ];
        let init_steps = [1i32, 2i32];

        let cs = 2000.0;
        let gens_raw = vec![
            [0.0, 0.0, 2.5, -1.5, 1.5, 100.0, 1000.0, 0.0],
            [1.0, 0.0, 2.5, -1.5, 1.5, 250.0, 2000.0, 0.0],
        ];
        let gens_sc: Vec<[f64; 7]> = gens_raw
            .iter()
            .map(|r| [r[0], r[1], r[2], r[3], r[4], r[5] / cs, r[6] / cs])
            .collect();
        let bounds = vec![[-1.0, 1.0]; 3];

        let make_buses = |step0: f64, step1: f64| {
            let mut b = vec![
                [0.01, 0.02, 0.95, 1.05, 0.0, 0.0],
                [0.01, 0.00, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
                [0.01, 0.00, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            ];
            b[shunts[0].bus][0] += shunts[0].gs_step * step0;
            b[shunts[0].bus][1] += shunts[0].bs_step * step0;
            b[shunts[1].bus][0] += shunts[1].gs_step * step1;
            b[shunts[1].bus][1] += shunts[1].bs_step * step1;
            b
        };

        let solve_one = |b_in: &[[f64; 6]], load: &[[f64; 2]]| {
            let mut s = OpfSolver::new(&ends, b_in, &base_lines, &gens_sc).unwrap();
            let mut bus_io = vec![[1.0, 0.0, -0.3, 0.0, 0.0, 0.0]; 3];
            let mut gen_io = vec![[0.6, 0.1, 0.0, 0.0]; 2];
            let mut th_io = vec![[0.0; 2]; 3];
            let mut ang_io: Vec<[f64; 3]> = bounds.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
            let it = s
                .solve(
                    load,
                    &mut bus_io,
                    &mut gen_io,
                    &mut th_io,
                    Some(&mut ang_io),
                    &OpfOptions {
                        tol: 1e-11,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert!(it >= 0);
            let ang_d: Vec<f64> = ang_io.iter().map(|r| r[2]).collect();
            let rep = audit_ac_opf(
                &ends, b_in, &base_lines, &bounds, &gens_raw, cs, load, &bus_io, &gen_io, &th_io,
                &ang_d, None, None, None, None, 1e-9,
            );
            assert!(rep.ok);
            (rep.cost, bus_io, th_io)
        };

        let loads = [
            vec![[0.0, 0.0], [0.25, 0.05], [0.85, 0.18]],
            vec![[0.0, 0.0], [0.35, 0.10], [0.95, 0.22]],
            vec![[0.0, 0.0], [0.40, 0.12], [1.05, 0.25]],
            vec![[0.0, 0.0], [0.30, 0.08], [0.90, 0.20]],
        ];

        let buses_nom = make_buses(f64::from(init_steps[0]), f64::from(init_steps[1]));
        let mut bus_sol_all = Vec::new();
        let mut th_sol_all = Vec::new();
        let mut ref_ex = Vec::new();
        for load in &loads {
            let (_, b_io, t_io) = solve_one(&buses_nom, load);
            ref_ex.push(compute_discrete_sensitivities_ex(
                &ends, &base_lines, &taps, &b_io, &t_io, cs,
            ));
            bus_sol_all.extend_from_slice(&b_io);
            th_sol_all.extend_from_slice(&t_io);
        }

        // Verify exact Richardson FD parity for c3_shunt_step_sensitivity (combined gs_step + bs_step).
        let (h1, h2) = (4e-4, 2e-4);
        let fd_sh0 = |h: f64| {
            let bp = make_buses(f64::from(init_steps[0]) + h, f64::from(init_steps[1]));
            let bm = make_buses(f64::from(init_steps[0]) - h, f64::from(init_steps[1]));
            (solve_one(&bp, &loads[1]).0 - solve_one(&bm, &loads[1]).0) / (2.0 * h)
        };
        let rich0 = (4.0 * fd_sh0(h2) - fd_sh0(h1)) / 3.0;
        let grad0 = c3_shunt_step_sensitivity(&shunts[0], bus_sol_all[3 + shunts[0].bus], cs);
        let rel0 = (rich0 - grad0).abs() / rich0.abs().max(1.0);
        assert!(rel0 < 1e-8, "shunt 0 FD={rich0:.12} vs exact={grad0:.12} (rel={rel0:.3e})");

        let fd_sh1 = |h: f64| {
            let bp = make_buses(f64::from(init_steps[0]), f64::from(init_steps[1]) + h);
            let bm = make_buses(f64::from(init_steps[0]), f64::from(init_steps[1]) - h);
            (solve_one(&bp, &loads[1]).0 - solve_one(&bm, &loads[1]).0) / (2.0 * h)
        };
        let rich1 = (4.0 * fd_sh1(h2) - fd_sh1(h1)) / 3.0;
        let grad1 = c3_shunt_step_sensitivity(&shunts[1], bus_sol_all[3 + shunts[1].bus], cs);
        let rel1 = (rich1 - grad1).abs() / rich1.abs().max(1.0);
        assert!(rel1 < 1e-8, "shunt 1 FD={rich1:.12} vs exact={grad1:.12} (rel={rel1:.3e})");

        // Verify bit-identical multi-period sensitivities (1 thread vs 4 threads, shared vs per-period).
        let mp_1 = compute_multi_period_sensitivities(
            4,
            3,
            &ends,
            PeriodSlice::Shared(&base_lines),
            PeriodSlice::Shared(&taps),
            &bus_sol_all,
            &th_sol_all,
            &[cs],
            1,
        )
        .unwrap();
        let lines_pp: Vec<[f64; 9]> = (0..4).flat_map(|_| base_lines.iter().copied()).collect();
        let taps_pp: Vec<f64> = (0..4).flat_map(|_| taps.iter().copied()).collect();
        let mp_4 = compute_multi_period_sensitivities(
            4,
            3,
            &ends,
            PeriodSlice::PerPeriod(&lines_pp),
            PeriodSlice::PerPeriod(&taps_pp),
            &bus_sol_all,
            &th_sol_all,
            &[cs; 4],
            4,
        )
        .unwrap();

        assert_eq!(mp_1.dj_dtap, mp_4.dj_dtap);
        assert_eq!(mp_1.dj_dphi, mp_4.dj_dphi);
        assert_eq!(mp_1.dj_dbs, mp_4.dj_dbs);
        assert_eq!(mp_1.dj_dgs, mp_4.dj_dgs);
        for t in 0..4 {
            assert_eq!(mp_1.period_dj_dtap(t), ref_ex[t].dj_dtap.as_slice());
            assert_eq!(mp_1.period_dj_dphi(t), ref_ex[t].dj_dphi.as_slice());
            assert_eq!(mp_1.period_dj_dbs(t), ref_ex[t].dj_dbs.as_slice());
            assert_eq!(mp_1.period_dj_dgs(t), ref_ex[t].dj_dgs.as_slice());
        }
    }

    #[test]
    fn test_c3_bounds_lattice_and_bus_guardrails() {
        // 3 buses, 2 branches (both transformers: 0 discrete OLTC/PST, 1 continuous C3).
        let ends = vec![[0, 1], [1, 2]];
        let transformers = vec![
            C3TransformerSpec {
                branch: 0,
                g_sr: 2.0, b_sr: -10.0, b_ch: 0.02,
                g_fr: 0.005, b_fr: -0.01, g_to: 0.004, b_to: -0.008,
                rate_sq: 4.0,
                tau_min: OLTC_TAP_MIN, tau_max: OLTC_TAP_MAX, tau_step: OLTC_TAP_STEP,
                phi_min: -0.20, phi_max: 0.20, phi_step: 0.04,
            },
            C3TransformerSpec {
                branch: 1,
                g_sr: 1.5, b_sr: -8.0, b_ch: 0.01,
                g_fr: 0.0, b_fr: 0.0, g_to: 0.0, b_to: 0.0,
                rate_sq: f64::INFINITY,
                tau_min: 0.92, tau_max: 1.08, tau_step: 0.0, // continuous
                phi_min: -0.15, phi_max: 0.15, phi_step: 0.0, // continuous
            },
        ];
        // Two shunts on bus 2 (to test per-bus guardrails) + one fixed shunt on bus 1.
        let shunts = vec![
            C3ShuntSpec { bus: 2, gs_step: 0.001, bs_step: 0.20, step_lb: -2, step_ub: 3 },
            C3ShuntSpec { bus: 2, gs_step: 0.001, bs_step: 0.15, step_lb: 1, step_ub: 4 },
            C3ShuntSpec { bus: 1, gs_step: 0.002, bs_step: 0.10, step_lb: 2, step_ub: 2 }, // fixed
        ];

        // 2 periods: period 1 turns off transformer 1 via xfr_active_t.
        let num_periods = 2;
        let xfr_tau_t = vec![1.003, 1.075, 1.000, 1.000]; // off-lattice 1.003 for discrete xfr 0
        let xfr_phi_t = vec![0.02, -0.145, 0.0, 0.0];
        let xfr_active_t = vec![1u8, 1u8, 1u8, 0u8];
        let shunt_steps_t = vec![0i32, 2i32, 2i32, 3i32, 4i32, 2i32];

        let base_lines = vec![[0.0; 9]; 2];
        let lines_pp = recompute_multi_period_admittance_c3(
            num_periods,
            &base_lines,
            &transformers,
            &xfr_tau_t,
            &xfr_phi_t,
            Some(&xfr_active_t),
            2,
        )
        .unwrap();
        // Inactive transformer in period 1 must have zero admittance and preserved rate_sq.
        assert_eq!(lines_pp[3][0..8], [0.0; 8]);
        assert!(lines_pp[3][8].is_infinite());

        // Synthetic primal-dual state with clear nonzero gradients.
        let bus_sol = vec![
            // period 0
            [1.02, 0.12, -1.2, -0.6, 0.0, 0.0],
            [0.99, 0.02, -1.5, -0.8, 0.0, 0.0],
            [0.96, -0.10, -2.0, -1.5, 0.0, 0.0],
            // period 1 (bus 2 has NaN voltage in test? No, keep finite; shunts pinned at upper bound!)
            [1.01, 0.08, -1.0, -0.4, 0.0, 0.0],
            [0.98, 0.00, -1.3, -0.7, 0.0, 0.0],
            [0.97, -0.06, -1.6, -1.2, 0.0, 0.0],
        ];
        let thermal_sol = vec![[0.2, 0.0], [0.0, 0.0], [0.1, 0.0], [0.0, 0.0]];

        let mut cfg = C3DiscreteControlConfig::default();
        cfg.min_predicted_gain = 1e-4;
        cfg.max_shunts_per_bus = 1; // Only 1 shunt may move on bus 2 per period!
        cfg.cont_tap_step = 0.02;
        cfg.cont_phi_step = 0.03;

        let prop = select_c3_greedy_batch_steps(
            num_periods,
            3,
            &ends,
            PeriodSlice::PerPeriod(&lines_pp),
            &bus_sol,
            &thermal_sol,
            &[1000.0, 1000.0],
            &shunts,
            &shunt_steps_t,
            &transformers,
            &xfr_tau_t,
            &xfr_phi_t,
            Some(&xfr_active_t),
            &cfg,
        )
        .unwrap();

        // Period 0: at most 1 shunt moved on bus 2 (shunt 0 has larger bs_step=0.20 vs 0.15).
        assert_eq!(prop.new_shunt_steps[0], 1);
        assert_eq!(prop.new_shunt_steps[1], 2); // blocked by max_shunts_per_bus=1
        assert_eq!(prop.new_shunt_steps[2], 2); // fixed shunt never moves
        // Period 1: shunts 0 & 1 are already at step_ub (3 & 4) and grad < 0 -> cannot exceed upper bound!
        assert_eq!(prop.new_shunt_steps[3], 3);
        assert_eq!(prop.new_shunt_steps[4], 4);
        // Inactive transformer 1 in period 1 must not move.
        assert_eq!(prop.new_xfr_tau[3], xfr_tau_t[3]);
        assert_eq!(prop.new_xfr_phi[3], xfr_phi_t[3]);
        // Discrete transformer 0 in period 0 must land strictly on its OLTC/PST lattice.
        let t0 = prop.new_xfr_tau[0];
        let k_t0 = ((t0 - OLTC_TAP_MIN) / OLTC_TAP_STEP).round();
        assert!((t0 - (OLTC_TAP_MIN + k_t0 * OLTC_TAP_STEP)).abs() < 1e-12);
        let p0 = prop.new_xfr_phi[0];
        let k_p0 = ((p0 - (-0.20)) / 0.04).round();
        assert!((p0 - (-0.20 + k_p0 * 0.04)).abs() < 1e-12);
        // Continuous transformer 1 in period 0 stays strictly clamped inside [tau_min, tau_max], [phi_min, phi_max].
        assert!(prop.new_xfr_tau[1] >= 0.92 && prop.new_xfr_tau[1] <= 1.08);
        assert!(prop.new_xfr_phi[1] >= -0.15 && prop.new_xfr_phi[1] <= 0.15);
        assert!(prop.total_predicted_delta_cost < 0.0);
    }

    #[test]
    fn test_c3_shunt_q_mismatch_projection_no_overshoot() {
        let shunts = vec![
            C3ShuntSpec { bus: 1, gs_step: 0.0, bs_step: 0.50, step_lb: 0, step_ub: 4 },
            C3ShuntSpec { bus: 1, gs_step: 0.0, bs_step: 0.25, step_lb: 0, step_ub: 4 },
            C3ShuntSpec { bus: 0, gs_step: 0.0, bs_step: -0.20, step_lb: 0, step_ub: 3 }, // reactor
        ];
        // 2 periods: period 0 needs +0.75 pu Q at bus 1 (vm=1.0) and -0.40 pu Q at bus 0 (vm=1.0).
        let bus_sol = vec![
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let bus_q_mis = vec![-0.40, 0.75, 0.0, 10.0];
        let init_steps = vec![0i32, 0, 0, 0, 0, 0];

        let rep1 = project_c3_shunts_from_q_mismatch(
            2, 2, &bus_sol, &bus_q_mis, &shunts, &init_steps, 1e-4, 1,
        )
        .unwrap();
        let rep4 = project_c3_shunts_from_q_mismatch(
            2, 2, &bus_sol, &bus_q_mis, &shunts, &init_steps, 1e-4, 4,
        )
        .unwrap();
        assert_eq!(rep1.new_shunt_steps, rep4.new_shunt_steps);
        assert_eq!(rep1.per_period_moved, rep4.per_period_moved);

        // Period 0 bus 1: remaining q_mis = 0.75 -> shunt 0 (0.50) takes +2? Wait: round(0.75/0.50)=2 -> rem=-0.25 -> shunt 1 (0.25) takes -1 (clamped at 0)!
        // Let's check exact residual: shunt 0 takes round(0.75/0.50)=2 (1.00), rem=-0.25, shunt 1 starts at 0 so can't step -1.
        // Now verify exact non-overshoot when starting at step 1 for shunt 1!
        let init_mid = vec![0i32, 1, 0, 0, 0, 0];
        let rep_mid = project_c3_shunts_from_q_mismatch(
            2, 2, &bus_sol, &bus_q_mis, &shunts, &init_mid, 1e-4, 2,
        )
        .unwrap();
        // Period 0 bus 1: shunt 0 moves 0 -> 2 (+1.00), rem = -0.25, shunt 1 moves 1 -> 0 (-0.25), exact net delta = +0.75!
        let net_bs_p0_b1 = f64::from(rep_mid.new_shunt_steps[0] - init_mid[0]) * 0.50
            + f64::from(rep_mid.new_shunt_steps[1] - init_mid[1]) * 0.25;
        assert!((net_bs_p0_b1 - 0.75).abs() < 1e-12, "net_bs={net_bs_p0_b1}");
        // Period 0 bus 0: reactor bs_step=-0.20, qm=-0.40 -> delta=+2 (steps 0 -> 2).
        assert_eq!(rep_mid.new_shunt_steps[2], 2);
        // Period 1 bus 1: huge qm=+10.0 -> both shunts saturate at step_ub=4 without exceeding bounds.
        assert_eq!(rep_mid.new_shunt_steps[3], 4);
        assert_eq!(rep_mid.new_shunt_steps[4], 4);
    }

    #[test]
    fn test_c3_multi_period_coordinate_ascent_real_acopf() {
        // 4-bus meshed AC-OPF grid with 2 parallel paths between cheap gen (bus 0) and load (bus 2/3):
        // - Branch 0 (0-1): controllable C3 PST + OLTC transformer (congested path -> PST re-routes flow!)
        // - Branch 1 (1-2): standard AC line with tight thermal limit
        // - Branch 2 (0-3): controllable continuous C3 transformer (tap + phase)
        // - Branch 3 (3-2): standard AC line
        // - Branch 4 (1-3): cross-tie AC line
        // - 2 controllable C3 shunts on load buses 2 & 3 (nonzero gs_step + bs_step)
        let ends = vec![[0, 1], [1, 2], [0, 3], [3, 2], [1, 3]];
        let transformers = vec![
            C3TransformerSpec {
                branch: 0,
                g_sr: 2.0, b_sr: -12.0, b_ch: 0.02,
                g_fr: 0.004, b_fr: -0.010, g_to: 0.003, b_to: -0.008,
                rate_sq: 1.6 * 1.6,
                tau_min: 0.90, tau_max: 1.10, tau_step: 0.00625,
                phi_min: -0.25, phi_max: 0.25, phi_step: 0.025,
            },
            C3TransformerSpec {
                branch: 2,
                g_sr: 1.8, b_sr: -10.0, b_ch: 0.015,
                g_fr: 0.002, b_fr: -0.006, g_to: 0.002, b_to: -0.005,
                rate_sq: 1.8 * 1.8,
                tau_min: 0.92, tau_max: 1.08, tau_step: 0.0, // continuous C3 tap
                phi_min: -0.20, phi_max: 0.20, phi_step: 0.0, // continuous C3 phase
            },
        ];
        let y_l1 = BranchAdmittance::from_pi_model(0.015, 0.075, 0.02, 1.0, 0.0);
        let y_l3 = BranchAdmittance::from_pi_model(0.020, 0.110, 0.02, 1.0, 0.0);
        let y_l4 = BranchAdmittance::from_pi_model(0.025, 0.120, 0.01, 1.0, 0.0);
        let base_lines = vec![
            transformers[0].recompute_admittance(1.0, 0.0),
            y_l1.to_line_row(0.65 * 0.65), // binding thermal corridor!
            transformers[1].recompute_admittance(1.0, 0.0),
            y_l3.to_line_row(1.6 * 1.6),
            y_l4.to_line_row(1.4 * 1.4),
        ];

        let shunts = vec![
            C3ShuntSpec { bus: 2, gs_step: 0.002, bs_step: 0.10, step_lb: 0, step_ub: 6 },
            C3ShuntSpec { bus: 3, gs_step: 0.002, bs_step: 0.08, step_lb: 0, step_ub: 6 },
        ];
        let base_bus_shunts = vec![[0.0, 0.0]; 4];

        let cs = 2000.0;
        let gens_raw = vec![
            [0.0, 0.0, 3.0, -0.6, 0.6, 50.0, 800.0, 0.0],   // cheap generator at bus 0
            [2.0, 0.0, 2.5, -0.4, 0.4, 250.0, 2200.0, 0.0], // expensive local generator at bus 2
        ];
        let gens_sc: Vec<[f64; 7]> = gens_raw
            .iter()
            .map(|r| [r[0], r[1], r[2], r[3], r[4], r[5] / cs, r[6] / cs])
            .collect();
        let bounds = vec![[-1.0, 1.0]; 5];

        let loads_t = vec![
            vec![[0.0, 0.0], [0.15, 0.08], [1.10, 0.48], [0.35, 0.15]],
            vec![[0.0, 0.0], [0.20, 0.10], [1.25, 0.55], [0.40, 0.18]],
            vec![[0.0, 0.0], [0.18, 0.09], [1.20, 0.52], [0.38, 0.16]],
            vec![[0.0, 0.0], [0.12, 0.06], [1.05, 0.45], [0.32, 0.14]],
        ];

        let init_states = vec![
            C3PeriodControlState {
                shunt_steps: vec![0, 0],
                xfr_tau: vec![1.0, 1.0],
                xfr_phi: vec![0.0, 0.0],
            };
            4
        ];

        let mut cfg = C3CoordinateAscentConfig::default();
        cfg.max_rounds = 8;
        cfg.max_batch_size = 6;
        cfg.min_cost_improvement = 1e-2;
        cfg.move_cfg.min_predicted_gain = 1e-2;
        cfg.move_cfg.cont_tap_step = 0.02;
        cfg.move_cfg.cont_phi_step = 0.04;
        cfg.move_cfg.n_threads = 2;

        let reports = run_multi_period_c3_coordinate_ascent(
            4,
            4,
            &ends,
            &shunts,
            &transformers,
            None,
            init_states,
            &cfg,
            |t, state| -> Result<C3PeriodEval, String> {
                let mut lines = base_lines.clone();
                for (xi, xf) in transformers.iter().enumerate() {
                    lines[xf.branch] = xf.recompute_admittance(state.xfr_tau[xi], state.xfr_phi[xi]);
                }
                let mut buses = vec![
                    [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
                    [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
                    [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
                    [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
                ];
                for (si, sh) in shunts.iter().enumerate() {
                    let (gs, bs) = sh.admittance_at(state.shunt_steps[si]);
                    buses[sh.bus][0] += gs;
                    buses[sh.bus][1] += bs;
                }
                let mut solver = OpfSolver::new(&ends, &buses, &lines, &gens_sc)
                    .map_err(|e| format!("solver init: {e:?}"))?;
                let mut bus_io = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; 4];
                let mut gen_io = vec![[0.9, 0.1, 0.0, 0.0], [0.7, 0.1, 0.0, 0.0]];
                let mut th_io = vec![[0.0; 2]; 5];
                let mut ang_io: Vec<[f64; 3]> = bounds.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
                let it = solver
                    .solve(
                        &loads_t[t],
                        &mut bus_io,
                        &mut gen_io,
                        &mut th_io,
                        Some(&mut ang_io),
                        &OpfOptions {
                            tol: 1e-9,
                            ..Default::default()
                        },
                    )
                    .map_err(|e| format!("solve err: {e:?}"))?;
                if it < 0 {
                    return Ok(C3PeriodEval {
                        cost: f64::INFINITY,
                        cost_scale: cs,
                        bus_sol: bus_io,
                        thermal_sol: th_io,
                        lines,
                        feasible: false,
                    });
                }
                let ang_d: Vec<f64> = ang_io.iter().map(|r| r[2]).collect();
                let rep = audit_ac_opf(
                    &ends, &buses, &lines, &bounds, &gens_raw, cs, &loads_t[t], &bus_io, &gen_io,
                    &th_io, &ang_d, None, None, None, None, 1e-6,
                );
                Ok(C3PeriodEval {
                    cost: rep.cost,
                    cost_scale: cs,
                    bus_sol: bus_io,
                    thermal_sol: th_io,
                    lines,
                    feasible: rep.ok,
                })
            },
        )
        .unwrap();

        assert_eq!(reports.len(), 4);
        let mut total_saving = 0.0;
        let mut total_sh_moves = 0usize;
        let mut total_tap_moves = 0usize;
        let mut total_phi_moves = 0usize;
        let mut flat_steps = Vec::new();
        let mut flat_taus = Vec::new();
        let mut flat_phis = Vec::new();

        for (t, rep) in reports.iter().enumerate() {
            assert!(
                rep.cost_reduction > 1.0,
                "period {t}: expected > $1.0 AC-OPF reduction, got {:.4} (base={:.2}, final={:.2})",
                rep.cost_reduction,
                rep.base_cost,
                rep.final_cost
            );
            assert!(rep.n_rounds_accepted > 0);
            total_saving += rep.cost_reduction;
            total_sh_moves += rep.n_shunt_moves;
            total_tap_moves += rep.n_tap_moves;
            total_phi_moves += rep.n_phase_moves;

            // Verify C3 bounds and discrete lattice on every final control.
            for (si, sh) in shunts.iter().enumerate() {
                let s = rep.final_state.shunt_steps[si];
                assert!(s >= sh.step_lb && s <= sh.step_ub);
            }
            for (xi, xf) in transformers.iter().enumerate() {
                let tau = rep.final_state.xfr_tau[xi];
                let phi = rep.final_state.xfr_phi[xi];
                assert!(tau >= xf.tau_min - 1e-12 && tau <= xf.tau_max + 1e-12);
                assert!(phi >= xf.phi_min - 1e-12 && phi <= xf.phi_max + 1e-12);
                if xf.tau_step > 0.0 {
                    assert!((tau - xf.snap_tap(tau)).abs() < 1e-12);
                }
                if xf.phi_step > 0.0 {
                    assert!((phi - xf.snap_phi(phi)).abs() < 1e-12);
                }
            }
            flat_steps.extend_from_slice(&rep.final_state.shunt_steps);
            flat_taus.extend_from_slice(&rep.final_state.xfr_tau);
            flat_phis.extend_from_slice(&rep.final_state.xfr_phi);
        }

        // Anti-no-op check: shunts, taps, AND phase shifters must all contribute on this congested grid.
        assert!(total_sh_moves > 0, "expected shunt moves > 0");
        assert!(total_tap_moves > 0, "expected tap moves > 0");
        assert!(total_phi_moves > 0, "expected phase moves > 0");
        assert!(total_saving > 10.0, "total_saving={total_saving:.2}");

        // Verify batch admittance & bus-period shunt assembly matches exact per-period states.
        let assembled_sh = assemble_multi_period_bus_shunts(
            4, 4, Some(&base_bus_shunts), &shunts, &flat_steps, 2,
        )
        .unwrap();
        let assembled_lines = recompute_multi_period_admittance_c3(
            4, &base_lines, &transformers, &flat_taus, &flat_phis, None, 2,
        )
        .unwrap();
        for t in 0..4 {
            assert!(
                (assembled_sh[t * 4 + 2][1] - f64::from(reports[t].final_state.shunt_steps[0]) * 0.10)
                    .abs()
                    < 1e-14
            );
            let expected_row = transformers[0].recompute_admittance(
                reports[t].final_state.xfr_tau[0],
                reports[t].final_state.xfr_phi[0],
            );
            assert_eq!(assembled_lines[t * 5], expected_row);
        }
    }

    #[test]
    fn test_utility_scale_20k_bus_48_periods_scaling() {
        // 20,000-bus meshed utility-scale network (200 x 100 grid = 20,000 buses, 39,700 branches)
        // across T = 48 periods with 1,000 controllable C3 shunts and 2,000 controllable C3 transformers.
        const ROWS: usize = 200;
        const COLS: usize = 100;
        const N_BUS: usize = ROWS * COLS; // 20,000
        const T: usize = 48;
        const N_SH: usize = 1_000;
        const N_XFR: usize = 2_000;

        let mut ends = Vec::with_capacity(2 * N_BUS);
        for r in 0..ROWS {
            for c in 0..COLS {
                let u = r * COLS + c;
                if c + 1 < COLS {
                    ends.push([u, u + 1]);
                }
                if r + 1 < ROWS {
                    ends.push([u, u + COLS]);
                }
            }
        }
        let m = ends.len();
        assert_eq!(N_BUS, 20_000);
        assert_eq!(m, 39_700);

        let base_y = recompute_admittance_c3(
            1.8, -11.5, 0.02, 0.002, -0.004, 0.002, -0.004, 1.0, 0.0, 9.0,
        );
        let mut base_lines = vec![base_y; m];
        let mut base_taps = vec![1.0_f64; m];

        let mut shunts = Vec::with_capacity(N_SH);
        for s in 0..N_SH {
            let bus = (s * 19 + 7) % N_BUS;
            let sign = if s % 5 == 0 { -1.0 } else { 1.0 };
            shunts.push(C3ShuntSpec {
                bus,
                gs_step: 0.0005 * ((s % 4) as f64),
                bs_step: sign * (0.05 + 0.01 * ((s % 5) as f64)),
                step_lb: 0,
                step_ub: 6,
            });
        }

        let mut transformers = Vec::with_capacity(N_XFR);
        for x in 0..N_XFR {
            let br = (x * 19 + 3) % m;
            let discrete = x % 2 == 0;
            let xf = C3TransformerSpec {
                branch: br,
                g_sr: 1.5 + 0.05 * ((x % 7) as f64),
                b_sr: -10.0 - 0.3 * ((x % 9) as f64),
                b_ch: 0.015,
                g_fr: 0.003,
                b_fr: -0.006,
                g_to: 0.002,
                b_to: -0.005,
                rate_sq: 6.25,
                tau_min: 0.90,
                tau_max: 1.10,
                tau_step: if discrete { OLTC_TAP_STEP } else { 0.0 },
                phi_min: -0.25,
                phi_max: 0.25,
                phi_step: if discrete { 0.025 } else { 0.0 },
            };
            let tau0 = 0.975 + 0.00625 * ((x % 9) as f64);
            let phi0 = -0.05 + 0.025 * ((x % 5) as f64);
            base_lines[br] = xf.recompute_admittance(tau0, phi0);
            base_taps[br] = tau0;
            transformers.push(xf);
        }

        // Populate deterministic synthetic multi-period primal-dual AC-OPF states (20k x 48).
        let mut bus_sol = vec![[0.0_f64; 6]; T * N_BUS];
        let mut thermal_sol = vec![[0.0_f64; 2]; T * m];
        let mut shunt_steps_t = vec![0i32; T * N_SH];
        let mut xfr_tau_t = vec![0.0_f64; T * N_XFR];
        let mut xfr_phi_t = vec![0.0_f64; T * N_XFR];
        let mut cost_scales = Vec::with_capacity(T);

        for t in 0..T {
            let load_wave = 0.75 + 0.45 * ((t as f64) * 0.1309).sin();
            cost_scales.push(1000.0 * load_wave);
            let b_off = t * N_BUS;
            for b in 0..N_BUS {
                let phase = ((b % 97) as f64) * 0.01 - 0.48;
                let vm = 0.96 + 0.08 * (((b + 31 * t) % 100) as f64) / 100.0;
                let va = 0.15 * load_wave * phase;
                let lp = -1.2 * load_wave - 0.02 * ((b % 23) as f64);
                let lq = -0.35 * load_wave * ((((b + 7 * t) % 19) as f64) - 9.0) / 9.0;
                bus_sol[b_off + b] = [vm, va, lp, lq, 0.0, 0.0];
            }
            let e_off = t * m;
            for e in (0..m).step_by(17) {
                thermal_sol[e_off + e] = [0.05 * load_wave, 0.02 * load_wave];
            }
            for s in 0..N_SH {
                shunt_steps_t[t * N_SH + s] = ((s + t) % 5) as i32 + 1;
            }
            for x in 0..N_XFR {
                xfr_tau_t[t * N_XFR + x] = base_taps[transformers[x].branch];
                xfr_phi_t[t * N_XFR + x] = -0.05 + 0.025 * ((x % 5) as f64);
            }
        }

        // 1. Full 20k-bus x 48-period sensitivities: 1 thread vs auto threads (bit-identical check).
        let t0 = Instant::now();
        let sens_1t = compute_multi_period_sensitivities(
            T,
            N_BUS,
            &ends,
            PeriodSlice::Shared(&base_lines),
            PeriodSlice::Shared(&base_taps),
            &bus_sol,
            &thermal_sol,
            &cost_scales,
            1,
        )
        .unwrap();
        let full_1t_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let mut sens_mt = compute_multi_period_sensitivities(
            T,
            N_BUS,
            &ends,
            PeriodSlice::Shared(&base_lines),
            PeriodSlice::Shared(&base_taps),
            &bus_sol,
            &thermal_sol,
            &cost_scales,
            0,
        )
        .unwrap();
        let full_mt_ms = t1.elapsed().as_secs_f64() * 1e3;

        // Also benchmark zero-allocation buffer reuse (steady-state polish round).
        let t1b = Instant::now();
        compute_multi_period_sensitivities_into(
            T,
            N_BUS,
            &ends,
            PeriodSlice::Shared(&base_lines),
            PeriodSlice::Shared(&base_taps),
            &bus_sol,
            &thermal_sol,
            &cost_scales,
            0,
            &mut sens_mt.dj_dtap,
            &mut sens_mt.dj_dphi,
            &mut sens_mt.dj_dbs,
            &mut sens_mt.dj_dgs,
        )
        .unwrap();
        let full_reuse_mt_ms = t1b.elapsed().as_secs_f64() * 1e3;

        assert_eq!(sens_1t.dj_dtap, sens_mt.dj_dtap);
        assert_eq!(sens_1t.dj_dphi, sens_mt.dj_dphi);
        assert_eq!(sens_1t.dj_dbs, sens_mt.dj_dbs);
        assert_eq!(sens_1t.dj_dgs, sens_mt.dj_dgs);

        // 2. Sparse-control multi-period Top-K candidate ranking (240k control evaluations).
        let mut cfg_1t = C3DiscreteControlConfig::default();
        cfg_1t.top_k_global = 256;
        cfg_1t.min_predicted_gain = 1e-2;
        cfg_1t.n_threads = 1;

        let mut cfg_mt = cfg_1t;
        cfg_mt.n_threads = 0;

        let t2 = Instant::now();
        let top_1t = rank_multi_period_c3_moves(
            T,
            N_BUS,
            &ends,
            PeriodSlice::Shared(&base_lines),
            &bus_sol,
            &thermal_sol,
            &cost_scales,
            &shunts,
            &shunt_steps_t,
            &transformers,
            &xfr_tau_t,
            &xfr_phi_t,
            None,
            &cfg_1t,
        )
        .unwrap();
        let rank_1t_ms = t2.elapsed().as_secs_f64() * 1e3;

        let t3 = Instant::now();
        let top_mt = rank_multi_period_c3_moves(
            T,
            N_BUS,
            &ends,
            PeriodSlice::Shared(&base_lines),
            &bus_sol,
            &thermal_sol,
            &cost_scales,
            &shunts,
            &shunt_steps_t,
            &transformers,
            &xfr_tau_t,
            &xfr_phi_t,
            None,
            &cfg_mt,
        )
        .unwrap();
        let rank_mt_ms = t3.elapsed().as_secs_f64() * 1e3;

        assert_eq!(top_1t.len(), 256);
        assert_eq!(top_mt.len(), 256);
        for (a, b) in top_1t.iter().zip(top_mt.iter()) {
            assert_eq!(a.period, b.period);
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.device_idx, b.device_idx);
            assert_eq!(a.predicted_delta_cost.to_bits(), b.predicted_delta_cost.to_bits());
        }
        // Verify sorted strictly non-decreasing and exact sensitivity agreement with full pass.
        for w in top_mt.windows(2) {
            assert!(w[0].predicted_delta_cost <= w[1].predicted_delta_cost);
        }
        for mv in &top_mt {
            let ref_grad = match mv.kind {
                DiscreteControlKind::ShuntStep => {
                    let sh = &shunts[mv.device_idx];
                    sens_mt.period_dj_dbs(mv.period)[sh.bus] * sh.bs_step
                        + sens_mt.period_dj_dgs(mv.period)[sh.bus] * sh.gs_step
                }
                DiscreteControlKind::TransformerTap => {
                    sens_mt.period_dj_dtap(mv.period)[mv.element_idx]
                }
                DiscreteControlKind::TransformerPhase => {
                    sens_mt.period_dj_dphi(mv.period)[mv.element_idx]
                }
            };
            let rel = (mv.sensitivity - ref_grad).abs() / ref_grad.abs().max(1.0);
            assert!(rel < 1e-12, "sensitivity mismatch: {} vs {}", mv.sensitivity, ref_grad);
        }

        // 3. Greedy batch step selection + C3 admittance & bus-shunt assembly across 20k x 48.
        let mut greedy_cfg = C3DiscreteControlConfig::default();
        greedy_cfg.top_k_per_period = 64;
        greedy_cfg.max_shunts_per_bus = 1;
        greedy_cfg.n_threads = 0;

        let t4 = Instant::now();
        let proposal = select_c3_greedy_batch_steps(
            T,
            N_BUS,
            &ends,
            PeriodSlice::Shared(&base_lines),
            &bus_sol,
            &thermal_sol,
            &cost_scales,
            &shunts,
            &shunt_steps_t,
            &transformers,
            &xfr_tau_t,
            &xfr_phi_t,
            None,
            &greedy_cfg,
        )
        .unwrap();
        let greedy_ms = t4.elapsed().as_secs_f64() * 1e3;

        let t5 = Instant::now();
        let updated_shunts = assemble_multi_period_bus_shunts(
            T, N_BUS, None, &shunts, &proposal.new_shunt_steps, 0,
        )
        .unwrap();
        let sh_asm_ms = t5.elapsed().as_secs_f64() * 1e3;

        let t6 = Instant::now();
        let updated_lines = recompute_multi_period_admittance_c3(
            T, &base_lines, &transformers, &proposal.new_xfr_tau, &proposal.new_xfr_phi, None, 0,
        )
        .unwrap();
        let adm_ms = t6.elapsed().as_secs_f64() * 1e3;

        assert_eq!(updated_shunts.len(), T * N_BUS);
        assert_eq!(updated_lines.len(), T * m);
        assert!(proposal.applied_moves.len() == T * 64);
        assert!(proposal.total_predicted_delta_cost < 0.0);
        assert!(proposal.n_shunt_moves + proposal.n_tap_moves + proposal.n_phase_moves == T * 64);

        // 4. Verify lazy 2-edge-preserving switch candidate ranking at 20k buses finishes fast.
        let t7 = Instant::now();
        let ang_dual = vec![0.0_f64; m];
        let sw_sens = compute_first_order_sensitivity(
            &ends,
            &base_lines,
            &bus_sol[0..N_BUS],
            &thermal_sol[0..m],
            &ang_dual,
            cost_scales[0],
        );
        let sw_cands = rank_switch_candidates(N_BUS, &ends, &sw_sens, true, 5);
        let sw_ms = t7.elapsed().as_secs_f64() * 1e3;
        assert_eq!(sw_cands.len(), 5);

        eprintln!(
            "[20k-bus x 48-period scaling] N={N_BUS}, M={m}, T={T}, n_sh={N_SH}, n_xfr={N_XFR} | \
             full_sens: 1T={full_1t_ms:.2}ms MT={full_mt_ms:.2}ms ({:.2}x) reuse_MT={full_reuse_mt_ms:.2}ms ({:.2}x) | \
             sparse_rank_top256: 1T={rank_1t_ms:.2}ms MT={rank_mt_ms:.2}ms ({:.2}x) | \
             greedy_batch={greedy_ms:.2}ms | shunt_asm={sh_asm_ms:.2}ms | adm_c3_48T={adm_ms:.2}ms | \
             scots_rank_top5_20k={sw_ms:.2}ms",
            full_1t_ms / full_mt_ms.max(1e-6),
            full_1t_ms / full_reuse_mt_ms.max(1e-6),
            rank_1t_ms / rank_mt_ms.max(1e-6),
        );
    }
}
