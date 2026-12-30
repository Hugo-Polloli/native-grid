use super::flow::Schedule;
use super::{Case, Result};
use native_grid_core::{audit::audit_pi, KktAuditReport, OpfOptions, OpfSolver};
use native_grid_ots::curvature::HardPoint;
use native_grid_pf::Solution;
use native_grid_scopf::ArrowheadScopf;

pub struct Dispatch {
    pub buses: Vec<[f64; 6]>,
    pub units: Vec<[f64; 4]>,
    pub thermal: Vec<[f64; 2]>,
    pub angle: Vec<f64>,
    pub iterations: i32,
    pub audit: KktAuditReport,
}

impl Dispatch {
    pub fn solve(
        case: &Case,
        lines: &[[f64; 9]],
        plan: &Schedule,
        base: &Solution,
    ) -> Result<Self> {
        let n = case.buses.len();
        let gens = case.scaled_generators();
        let mut opf = OpfSolver::new(&case.ends, &case.buses, lines, &gens)?;
        let anchor = base.voltage[case.slack];
        let mut buses: Vec<_> = base
            .voltage
            .iter()
            .map(|&v| {
                let z = v * anchor.conj();
                [v.norm(), z.im.atan2(z.re), -0.3, 0., 0., 0.]
            })
            .collect();

        // Share the solved reactive injection over the capability of the
        // online units at each bus. The slack also takes the real mismatch.
        let mut p_span = vec![0.; n];
        for g in &gens {
            p_span[g[0] as usize] += g[2] - g[1];
        }
        let mut units: Vec<_> = gens
            .iter()
            .zip(&plan.generation)
            .map(|(g, &pg)| {
                let i = g[0] as usize;
                let bus = plan.buses[i];
                let slack = if i == plan.slack && p_span[i] > 0. {
                    (base.injection[i].re - bus.p) * (g[2] - g[1]) / p_span[i]
                } else {
                    0.
                };
                let frac = if bus.q_max > bus.q_min {
                    ((base.injection[i].im - bus.q_min) / (bus.q_max - bus.q_min)).clamp(0., 1.)
                } else {
                    0.
                };
                [
                    (pg + slack).clamp(g[1], g[2]),
                    g[3] + frac * (g[4] - g[3]),
                    0.,
                    0.,
                ]
            })
            .collect();
        let mut thermal = vec![[0.; 2]; lines.len()];
        let mut bounds: Vec<_> = case.angles.iter().map(|&[lo, hi]| [lo, hi, 0.]).collect();
        let options = OpfOptions {
            tol: 1e-8,
            ..Default::default()
        };
        let iterations = opf.solve(
            &case.load,
            &mut buses,
            &mut units,
            &mut thermal,
            Some(&mut bounds),
            &options,
        )?;
        let angle: Vec<_> = bounds.iter().map(|b| b[2]).collect();
        let audit = audit_pi(
            &case.ends,
            &case.buses,
            &case.pi,
            &case.angles,
            &case.generators,
            case.cost_scale,
            &case.load,
            &buses,
            &units,
            &thermal,
            &angle,
            1e-6,
        );
        if iterations < 0 || !audit.ok {
            return Err(format!("hard AC solve failed after {iterations} steps: {audit:?}").into());
        }
        Ok(Self {
            buses,
            units,
            thermal,
            angle,
            iterations,
            audit,
        })
    }

    pub fn point<'a>(&'a self, case: &'a Case, lines: &'a [[f64; 9]]) -> HardPoint<'a> {
        HardPoint {
            ends: &case.ends,
            buses: &case.buses,
            lines,
            angles: &case.angles,
            generators: &case.generators,
            cost_scale: case.cost_scale,
            load: &case.load,
            bus: &self.buses,
            dispatch: &self.units,
            thermal: &self.thermal,
            angle_dual: &self.angle,
        }
    }
}

pub struct Preventive {
    pub solver: ArrowheadScopf,
    pub generators: Vec<usize>,
    pub cuts: Vec<usize>,
    pub cost: f64,
    pub iterations: usize,
    pub residual: f64,
    pub solve_ms: f64,
}

impl Preventive {
    pub fn solve(case: &Case, lines: &[[f64; 9]], cuts: &[usize], threads: usize) -> Result<Self> {
        let gens = case.scaled_generators();
        let generators: Vec<_> = gens
            .iter()
            .enumerate()
            .filter(|(_, g)| g[1] < g[2] && g[0] as usize != case.slack)
            .map(|(i, _)| i)
            .collect();
        let outages: Vec<_> = cuts.iter().map(|&e| e as i64).collect();
        let mut solver = ArrowheadScopf::new(
            &case.ends,
            &case.buses,
            lines,
            &case.angles,
            &gens,
            &case.load,
            &outages,
            1.,
            &generators,
            &vec![0.; generators.len()],
            threads,
        )?;
        let report = solver.solve(180, 1e-7);
        if !report.converged {
            return Err(format!("coupled OPF failed: {report:?}").into());
        }
        let base = solver.solution(0).ok_or("missing intact scenario")?;
        let cost: f64 = case
            .generators
            .iter()
            .zip(base.generators)
            .map(|(g, x)| (g[5] * x[0] + g[6]) * x[0] + g[7])
            .sum();
        let mut residual = 0_f64;
        for k in 0..=cuts.len() {
            let s = solver.solution(k).ok_or("missing scenario")?;
            let mut pi = case.pi.clone();
            let mut ends = case.ends.clone();
            let mut angles = case.angles.clone();
            let mut objective = case.generators.clone();
            // The coupling term pi_k (P_k - P_0) is linear in each
            // scenario. Only the intact dispatch incurs production cost.
            if k == 0 {
                for j in 1..=cuts.len() {
                    let child = solver.solution(j).ok_or("missing coupling")?;
                    for (&g, &dual) in generators.iter().zip(child.ramp) {
                        objective[g][6] -= case.cost_scale * dual;
                    }
                }
            } else {
                let edge = cuts[k - 1];
                pi.remove(edge);
                ends.remove(edge);
                angles.remove(edge);
                for g in &mut objective {
                    g[5..].fill(0.);
                }
                for (&g, &dual) in generators.iter().zip(s.ramp) {
                    objective[g][6] = case.cost_scale * dual;
                    residual = residual.max((s.generators[g][0] - base.generators[g][0]).abs());
                }
            }
            let check = audit_pi(
                &ends,
                &case.buses,
                &pi,
                &angles,
                &objective,
                case.cost_scale,
                &case.load,
                s.bus,
                s.generators,
                s.thermal,
                s.angle,
                1e-6,
            );
            if !check.ok {
                return Err(format!("scenario {k} failed verification: {check:?}").into());
            }
            residual = residual.max(check.kkt).max(check.ineq);
        }
        if residual >= 1e-6 {
            return Err("preventive equality violation".into());
        }
        Ok(Self {
            solver,
            generators,
            cuts: cuts.to_vec(),
            cost,
            iterations: report.iterations,
            solve_ms: report.timing_ms[0],
            residual,
        })
    }
}
