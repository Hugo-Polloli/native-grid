use super::{Case, Result};
use native_grid_pf::{Branch, Bus, BusType, Complex as C, Network, Solution};

pub fn network(case: &Case) -> Result<Network> {
    let shunt = case.buses.iter().map(|b| C::new(b[0], b[1])).collect();
    let branches = case
        .ends
        .iter()
        .zip(&case.pi)
        .map(|(&[from, to], &[r, x, charging, tap, shift, _])| Branch {
            from,
            to,
            r,
            x,
            charging,
            tap,
            shift: shift.to_radians(),
        })
        .collect();
    Ok(Network::new(shunt, branches)?)
}

pub struct Schedule {
    pub buses: Vec<Bus>,
    pub slack: usize,
    pub generation: Vec<f64>,
    pub initial_gap: f64,
}

impl Schedule {
    /// Share the forecast imbalance and a 1% loss allowance in proportion
    /// to spare capacity. The slack then covers the actual loss difference.
    pub fn new(case: &Case) -> Result<Self> {
        let total: f64 = case.load.iter().map(|r| r[0]).sum();
        let initial: f64 = case.setpoints.iter().map(|r| r[0]).sum();
        let change = 1.01 * total - initial;
        let towards = if change >= 0. { 2 } else { 1 };
        let available: f64 = case.generators.iter().map(|r| r[towards]).sum::<f64>() - initial;
        let share = if change == 0. { 0. } else { change / available };
        if !(0. ..=1.).contains(&share) {
            return Err("insufficient active reserve for the schedule".into());
        }
        let mut buses: Vec<_> = case
            .load
            .iter()
            .map(|&[p, q]| Bus {
                kind: BusType::Pq,
                p: -p,
                q: -q,
                vm: 1.,
                q_min: -q,
                q_max: -q,
            })
            .collect();
        let mut capacity = vec![0.; buses.len()];
        let mut online = vec![false; buses.len()];
        let mut generation = Vec::new();
        for (g, &[p, q, vm]) in case.generators.iter().zip(&case.setpoints) {
            let i = g[0] as usize;
            if p < g[1] || p > g[2] {
                return Err("file schedule outside generator bounds".into());
            }
            let pg = p + share * (g[towards] - p);
            generation.push(pg);
            let bus = &mut buses[i];
            if online[i] && (bus.vm - vm).abs() > 1e-9 {
                return Err(
                    format!("conflicting voltage targets at bus {}", case.bus_numbers[i]).into(),
                );
            }
            bus.p += pg;
            bus.q += q;
            bus.vm = vm;
            bus.q_min += g[3];
            bus.q_max += g[4];
            if case.bus_types[i] == 2 {
                bus.kind = BusType::Pv;
            }
            online[i] = true;
            capacity[i] += g[2];
        }
        // The RTE reference sets the angle for OPF but has no online unit.
        // PF needs a source that can balance losses.
        let mut slack = case.slack;
        if !online[slack] {
            for i in 0..buses.len() {
                if online[i] && (!online[slack] || capacity[i] > capacity[slack]) {
                    slack = i;
                }
            }
        }
        buses[slack].kind = BusType::Slack;
        Ok(Self {
            buses,
            slack,
            generation,
            initial_gap: (total - initial) * case.base_mva,
        })
    }
}

#[derive(Default)]
pub struct FlowCheck {
    pub mismatch: f64,
    pub voltage: f64,
    pub mva: f64,
    pub angle: f64,
    pub generation: f64,
}

impl FlowCheck {
    pub fn violated(&self) -> bool {
        self.mva
            .max(self.voltage)
            .max(self.angle)
            .max(self.generation)
            > 1e-6
    }
}

/// Accumulate terminal powers directly through the ideal transformer and
/// series current. This calculation does not use the solver's Y matrix.
pub fn check(
    case: &Case,
    plan: &Schedule,
    sol: &Solution,
    cut: Option<usize>,
) -> Result<FlowCheck> {
    let mut report = FlowCheck::default();
    let mut injection: Vec<_> = case
        .buses
        .iter()
        .zip(&sol.voltage)
        .map(|(b, v)| C::new(b[0], -b[1]) * v.norm().powi(2))
        .collect();
    let angle = |z: C| z.im.atan2(z.re);
    for (e, (&[i, j], &[r, x, b, t, shift, limit])) in case.ends.iter().zip(&case.pi).enumerate() {
        if Some(e) == cut {
            continue;
        }
        let (s, c) = shift.to_radians().sin_cos();
        let u = sol.voltage[i] / C::new(c * t, s * t);
        let v = sol.voltage[j];
        let current = (u - v) / C::new(r, x);
        let y = C::new(0., b * 0.5);
        let sf = u * (current + y * u).conj();
        let st = v * (-current + y * v).conj();
        injection[i] += sf;
        injection[j] += st;
        report.mva = report.mva.max(sf.norm().max(st.norm()) - limit.sqrt());
        let delta = angle(sol.voltage[i] * v.conj());
        let [lo, hi] = case.angles[e];
        report.angle = report.angle.max(delta - hi).max(lo - delta);
    }
    let mut lower = vec![0.; injection.len()];
    let mut upper = vec![0.; injection.len()];
    for g in &case.generators {
        lower[g[0] as usize] += g[1];
        upper[g[0] as usize] += g[2];
    }
    for (i, &power) in injection.iter().enumerate() {
        let b = plan.buses[i];
        let v = sol.voltage[i].norm();
        if !power.is_finite() || !v.is_finite() {
            return Err("nonfinite power flow".into());
        }
        let mut err = (power - sol.injection[i]).norm();
        if b.kind != BusType::Slack {
            err = err.max((power.re - b.p).abs());
        }
        if b.kind == BusType::Pv && b.q_min == b.q_max {
            err = err.max((power.im - b.q_min).abs());
        } else if b.kind == BusType::Pq {
            err = err.max((power.im - b.q).abs());
        } else {
            err = match sol.limited[i] {
                -1 => err.max((power.im - b.q_min).abs()).max(b.vm - v),
                1 => err.max((power.im - b.q_max).abs()).max(v - b.vm),
                0 => err.max((v - b.vm).abs()),
                _ => return Err("unknown reactive limit state".into()),
            };
        }
        report.mismatch = report.mismatch.max(err);
        let pg = power.re + case.load[i][0];
        report.generation = report
            .generation
            .max(lower[i] - pg)
            .max(pg - upper[i])
            .max(b.q_min - power.im)
            .max(power.im - b.q_max);
        report.voltage = report
            .voltage
            .max(case.buses[i][2] - v)
            .max(v - case.buses[i][3]);
    }
    if report.mismatch >= 1e-9 {
        return Err(format!(
            "PF check failed at cut {cut:?} with mismatch {}",
            report.mismatch
        )
        .into());
    }
    Ok(report)
}
