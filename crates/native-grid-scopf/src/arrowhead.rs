//! Exact coupled Block-Arrowhead Schur preventive/corrective AC-SCOPF engine
//! with two-pass damping (zero external crates, pure std Rust).
//!
//! Mathematical structure:
//! Base scenario `k = 0` and `K` contingency scenarios `k = 1..=K` couple solely through
//! base active power dispatch `u = dPg_0[C]` (dimension `n_c <= n_g`).
//! Both preventive (`Pg_k == Pg_0`) and ramp-bounded corrective (`|Pg_k - Pg_0| <= Delta_g`)
//! constraints reduce locally to a strictly symmetric Block-Arrowhead KKT system:
//!
//! ```text
//! [ K_0          B_0 ] [ y_0 ]   [ r_0 ]
//! [     ...      ... ] [ ... ] = [ ... ]
//! [         K_K  B_K ] [ y_K ]   [ r_K ]
//! [ B_0^T..B_K^T H_u ] [  u  ]   [ r_u ]
//! ```
//!
//! Scenarios share one supernodal symbolic plan and factor independent
//! numerical blocks. Compact forward paths give the transfers needed for
//! the symmetric generator border. Predictor and corrector reuse all factors.
#![allow(clippy::all)]

mod augmented;
mod schur;
use augmented::Augmented;
use native_grid_core::opf::spatial::{CompactSchur, ScenarioPool, SpatialFactor};
use native_grid_core::types::terminal_flows;
use native_grid_core::{
    fast_min_fill_and_postorder, OpfOptions, OpfSolver, SymbolicPlan, V, ZERO_M as ZERO,
};
use schur::DenseSchur;
use std::slice;
use std::sync::Arc;
use std::time::Instant;

// Interior-Point Barrier Primitives (Mehrotra Predictor-Corrector)
// ============================================================================

#[derive(Default, Copy, Clone)]
struct Bound {
    base: f64,
    slope: f64,
}

#[inline(always)]
fn fb_ncp(u: f64, v: f64) -> f64 {
    let au = u.abs();
    let av = v.abs();
    let big = au.max(av);
    let small = au.min(av);
    let corr = if big == 0.0 {
        0.0
    } else {
        small * (small / (u.hypot(v) + big))
    };
    let rem = if au >= av {
        v + 2.0 * u.min(0.0)
    } else {
        u + 2.0 * v.min(0.0)
    };
    (rem - corr).abs()
}

#[derive(Clone, Copy, Default)]
struct Interior {
    active: bool,
    slack: f64,
    z: f64,
    margin: f64,
    prox: f64,
    ds_aff: f64,
    dz_aff: f64,
    ds: f64,
    dz: f64,
}

impl Interior {
    fn init(&mut self, margin: f64, z_init: f64, push: f64, mu_init: f64) {
        self.active = true;
        self.slack = margin.max(push);
        self.z = z_init.max(mu_init / self.slack).max(1e-20);
    }

    fn linearize_aff(&mut self, margin: f64, prox: f64) -> Bound {
        if !self.active {
            return Bound::default();
        }
        self.margin = margin;
        self.prox = prox;
        let denom = self.slack + prox * self.z;
        Bound {
            base: self.z - (self.z * margin) / denom,
            slope: self.z / denom,
        }
    }

    fn direction_aff(&mut self, dx: f64, step: &mut [f64; 2]) {
        if !self.active {
            return;
        }
        let denom = self.slack + self.prox * self.z;
        self.dz_aff = -self.z * (self.margin - dx) / denom;
        self.ds_aff = (self.margin - dx - self.slack) + self.prox * self.dz_aff;
        if self.ds_aff < 0.0 {
            step[0] = step[0].min(-self.slack / self.ds_aff);
        }
        if self.dz_aff < 0.0 {
            step[1] = step[1].min(-self.z / self.dz_aff);
        }
    }

    fn linearize_cor(&self, target: f64, use_mcc: bool) -> Bound {
        if !self.active {
            return Bound::default();
        }
        let denom = self.slack + self.prox * self.z;
        let cross = if use_mcc {
            (self.ds_aff * self.dz_aff).clamp(-10.0 * target.max(1e-8), 10.0 * target.max(1e-8))
        } else {
            0.0
        };
        let tau = target - cross;
        Bound {
            base: self.z + (tau - self.z * self.margin) / denom,
            slope: self.z / denom,
        }
    }

    fn direction_cor(
        &mut self,
        dx: f64,
        target: f64,
        use_mcc: bool,
        tau_ftb: f64,
        step: &mut [f64; 2],
    ) {
        if !self.active {
            return;
        }
        let denom = self.slack + self.prox * self.z;
        let cross = if use_mcc {
            (self.ds_aff * self.dz_aff).clamp(-10.0 * target.max(1e-8), 10.0 * target.max(1e-8))
        } else {
            0.0
        };
        let tau = target - cross;
        self.dz = (tau - self.z * (self.margin - dx)) / denom;
        self.ds = (self.margin - dx - self.slack) + self.prox * self.dz;
        if self.ds < 0.0 {
            step[0] = step[0].min(-tau_ftb * self.slack / self.ds);
        }
        if self.dz < 0.0 {
            step[1] = step[1].min(-tau_ftb * self.z / self.dz);
        }
    }

    fn advance(&mut self, step: [f64; 2]) -> f64 {
        if !self.active {
            return 0.0;
        }
        self.slack = (self.slack + step[0] * self.ds).max(1e-14);
        self.z = (self.z + step[1] * self.dz).max(1e-20);
        self.z
    }

    fn comp_pair(&self, aff_step: [f64; 2]) -> (f64, f64, usize) {
        if !self.active {
            return (0.0, 0.0, 0);
        }
        let s_aff = (self.slack + aff_step[0] * self.ds_aff).max(0.0);
        let z_aff = (self.z + aff_step[1] * self.dz_aff).max(0.0);
        (self.slack * self.z, s_aff * z_aff, 1)
    }
}

#[derive(Clone, Copy, Default)]
struct Pair {
    fixed: bool,
    lo: Interior,
    hi: Interior,
    fixed_base: f64,
    fixed_slope: f64,
}

const FIXED_PROX: f64 = 1e-6;

impl Pair {
    fn init(&mut self, x: f64, lo: f64, hi: f64, dual: f64, push: f64, mu_init: f64) {
        if lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= 1e-12 {
            self.fixed = true;
            self.lo.active = false;
            self.hi.active = false;
            return;
        }
        self.fixed = false;
        if lo.is_finite() {
            self.lo.init(x - lo, (-dual).max(0.0), push, mu_init);
        } else {
            self.lo.active = false;
        }
        if hi.is_finite() {
            self.hi.init(hi - x, dual.max(0.0), push, mu_init);
        } else {
            self.hi.active = false;
        }
    }

    fn linearize_aff(&mut self, x: f64, lo: f64, hi: f64, dual: f64) -> Bound {
        if self.fixed {
            let slope = dual.abs().clamp(1.0, 1e5) / FIXED_PROX;
            let base = dual + (x - lo) * slope;
            self.fixed_base = base;
            self.fixed_slope = slope;
            return Bound { base, slope };
        }
        let prox = 1e-6 / dual.abs().clamp(1.0, 1e5);
        let a = if self.lo.active {
            self.lo.linearize_aff(x - lo, prox)
        } else {
            Bound::default()
        };
        let b = if self.hi.active {
            self.hi.linearize_aff(hi - x, prox)
        } else {
            Bound::default()
        };
        Bound {
            base: b.base - a.base,
            slope: b.slope + a.slope,
        }
    }

    fn direction_aff(&mut self, dx: f64, step: &mut [f64; 2]) {
        if self.fixed {
            return;
        }
        self.lo.direction_aff(-dx, step);
        self.hi.direction_aff(dx, step);
    }

    fn linearize_cor(&self, target: f64, use_mcc: bool) -> Bound {
        if self.fixed {
            return Bound {
                base: self.fixed_base,
                slope: self.fixed_slope,
            };
        }
        let a = self.lo.linearize_cor(target, use_mcc);
        let b = self.hi.linearize_cor(target, use_mcc);
        Bound {
            base: b.base - a.base,
            slope: b.slope + a.slope,
        }
    }

    fn direction_cor(
        &mut self,
        dx: f64,
        target: f64,
        use_mcc: bool,
        tau_ftb: f64,
        step: &mut [f64; 2],
    ) {
        if self.fixed {
            return;
        }
        self.lo.direction_cor(-dx, target, use_mcc, tau_ftb, step);
        self.hi.direction_cor(dx, target, use_mcc, tau_ftb, step);
    }

    fn advance(&mut self, step: [f64; 2], dx: f64, cur_dual: f64) -> f64 {
        if self.fixed {
            let proposed = self.fixed_base + self.fixed_slope * dx;
            return cur_dual + step[1] * (proposed - cur_dual);
        }
        if !self.lo.active && !self.hi.active {
            return 0.0;
        }
        self.hi.advance(step) - self.lo.advance(step)
    }

    fn comp_pair(&self, aff_step: [f64; 2]) -> (f64, f64, usize) {
        if self.fixed {
            return (0.0, 0.0, 0);
        }
        let (a0, a1, ac) = self.lo.comp_pair(aff_step);
        let (b0, b1, bc) = self.hi.comp_pair(aff_step);
        (a0 + b0, a1 + b1, ac + bc)
    }
}

// ============================================================================
// Per-Scenario Block K_k State & Exact Local Elimination
// ============================================================================

#[derive(Default, Copy, Clone)]
struct GenLocalStep {
    grad_no_box: f64, // c2*x + c1 + lam_bus (without box base)
    inv: f64,         // (c2 + reg + slope)^(-1)
    r_aff: f64,
    r_cor: f64,
}

#[derive(Default, Copy, Clone)]
struct CoupledLocalStep {
    sigma: f64,
    inv_d: f64, // alpha = 1 / (reg + box_slope + sigma)
    eta: f64,   // sigma / D
    tau: f64,   // sigma * (1 - eta)
    r_aff: f64,
    r_cor: f64,
    border_rhs_aff: f64,
    border_rhs_cor: f64,
}

#[derive(Clone)]
struct StartPoint {
    bus: Vec<[f64; 6]>,
    gen: Vec<[f64; 4]>,
    thermal: Vec<[f64; 2]>,
    angle: Vec<[f64; 3]>,
}

impl StartPoint {
    fn transformer(s: &Scenario) -> Self {
        let n = s.nb;
        let mut weights = Vec::with_capacity(s.ne);
        let mut log_tap = Vec::with_capacity(s.ne);
        let mut shift = Vec::with_capacity(s.ne);
        for &[gf, bf, gft, bft, gt, bt, gtf, btf, _] in &s.lines {
            weights.push(gft * gft + bft * bft);
            // Equal charging on both sides gives |Ytt| / |Yff| = tap^2.
            let tap_sq = gt.hypot(bt) / gf.hypot(bf);
            log_tap.push(if tap_sq.is_finite() && tap_sq > 0. {
                0.5 * tap_sq.ln()
            } else {
                0.
            });
            // Yft / Ytf carries twice the phase shift. Series conductance
            // distinguishes the two possible half angles when it is nonzero.
            let mut phase = 0.5 * (bft * gtf - gft * btf).atan2(gft * gtf + bft * btf);
            if (gft + gtf) * gt > 0. {
                phase = native_grid_core::wrap_shift_rad(phase + std::f64::consts::PI);
            }
            shift.push(phase);
        }
        let slack = s.buses.iter().position(|b| b[4] == b[5]).unwrap_or(0);
        let mut vm = vec![1.; n];
        let mut va = vec![0.; n];
        if native_grid_core::opf::solve_laplacian_2rhs_standalone(
            n, &s.ends, &weights, &log_tap, &shift, slack, &mut vm, &mut va,
        ) != 0
        {
            vm.fill(1.);
            va.fill(0.);
        }
        let bus = s
            .buses
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let a = if b[4] == b[5] { b[4] } else { va[i] };
                [vm[i], a, -0.3, 0., 0., 0.]
            })
            .collect();
        let lower: f64 = s.gen_spec.iter().map(|v| v[1]).sum();
        let cap: f64 = s.gen_spec.iter().map(|v| v[2] - v[1]).sum();
        let demand: f64 = s.load.iter().map(|v| v[0]).sum();
        let fraction = if cap > 1e-12 {
            ((1.02 * demand - lower) / cap).clamp(0., 1.)
        } else {
            0.
        };
        let generators = s
            .gen_spec
            .iter()
            .map(|v| {
                [
                    v[1] + (v[2] - v[1]) * fraction,
                    0_f64.clamp(v[3], v[4]),
                    0.,
                    0.,
                ]
            })
            .collect();
        Self {
            bus,
            gen: generators,
            thermal: vec![[0.; 2]; s.ne],
            angle: s.ang_bounds.iter().map(|&[lo, hi]| [lo, hi, 0.]).collect(),
        }
    }

    fn dispatch(&self, s: &Scenario, bounds: &[[f64; 7]], tol: f64) -> Option<Self> {
        let mut opf = OpfSolver::new(&s.ends, &s.buses, &s.lines, bounds).ok()?;
        opf.set_internal_threads(1);
        let mut point = self.clone();
        let options = OpfOptions {
            tol: tol.min(1e-8),
            ..OpfOptions::default()
        };
        let it = opf
            .solve(
                &s.load,
                &mut point.bus,
                &mut point.gen,
                &mut point.thermal,
                Some(&mut point.angle),
                &options,
            )
            .ok()?;
        (it >= 0).then_some(point)
    }
}

struct Scenario {
    is_base: bool,
    nb: usize,
    ne: usize,
    ng: usize,
    plan: SpatialFactor,
    rank: Arc<[usize]>,
    links: Vec<usize>,
    ends: Vec<[usize; 2]>,
    buses: Vec<[f64; 6]>, // gs, bs, vmin, vmax, amin, amax (inf/-inf for non-slack)
    lines: Vec<[f64; 9]>, // Gff, Bff, Gft, Bft, Gtt, Btt, Gtf, Btf, rate_sq (inf if unrated)
    ang_bounds: Vec<[f64; 2]>,
    gen_spec: Vec<[f64; 7]>, // bus, pmin, pmax, qmin, qmax, c2_scaled, c1_scaled
    load: Vec<[f64; 2]>,

    // Coupling metadata shared across scenarios
    nc: usize,
    gen_to_cpl: Vec<i32>, // ng -> -1 or c in 0..nc
    cpl_gens: Vec<usize>, // nc -> g
    cpl_deltas: Vec<f64>, // nc -> Delta_c (0.0 => preventive equality)
    n_ubus: usize,
    cpl_to_ubus: Vec<usize>,

    // Primal-dual state (original bus indexing)
    bus: Vec<[f64; 6]>,     // [V, theta, lp, lq, mv, mt]
    gen: Vec<[f64; 4]>,     // [pg, qg, zp, zq]
    thermal: Vec<[f64; 2]>, // [mu_f, mu_t]
    angle_dual: Vec<f64>,   // signed multiplier gamma_e
    ramp_dual: Vec<f64>,    // nc: signed multiplier pi_{g,k} (k >= 1)

    // Barrier path
    box_path: Vec<[Pair; 2]>,
    gen_path: Vec<[Pair; 2]>,
    line_path: Vec<[Interior; 2]>,
    angle_path: Vec<Pair>,
    ramp_path: Vec<Pair>, // nc (used when !is_base && delta > 0)

    // Saved per-iteration linearization & RHS (in permuted order for plan!)
    raw_stat: Vec<[f64; 2]>, // orig bus: non-box stationarity terms (flows + shunts)
    raw_pf: Vec<[f64; 2]>,   // orig bus: h_P, h_Q
    thermal_jac: Vec<[V; 2]>,
    gen_step: Vec<[GenLocalStep; 2]>,
    cpl_step: Vec<CoupledLocalStep>,

    // Linear solve workspaces (permuted order)
    rhs_buf: Vec<V>,   // n_b
    w_vec: Vec<V>,     // n_b: K_k^{-1} r_k
    y_vec: Vec<V>,     // n_b: final step in permuted order
    schur_s: Vec<f64>, // nc x nc symmetric contribution B_k^T K_k^{-1} B_k
    schur_g: Vec<f64>, // nc: B_k^T w_k
    step: [f64; 2],
    factored: bool,
    extra_p: f64,
    last_kkt: f64,
}

impl Scenario {
    fn new(
        is_base: bool,
        rank: Arc<[usize]>,
        links: Vec<usize>,
        pattern: Arc<CompactSchur>,
        ends: Vec<[usize; 2]>,
        buses: Vec<[f64; 6]>,
        lines: Vec<[f64; 9]>,
        ang_bounds: Vec<[f64; 2]>,
        gen_spec: Vec<[f64; 7]>,
        load: Vec<[f64; 2]>,
        cpl_gens: Vec<usize>,
        cpl_deltas: Vec<f64>,
    ) -> Self {
        let nb = buses.len();
        let ne = ends.len();
        let ng = gen_spec.len();
        let nc = cpl_gens.len();
        let mut gen_to_cpl = vec![-1i32; ng];
        for (c, &g) in cpl_gens.iter().enumerate() {
            gen_to_cpl[g] = c as i32;
        }
        let n_ubus = pattern.width();
        let cpl_to_ubus = (0..nc).map(|c| pattern.column(c)).collect();
        Self {
            is_base,
            nb,
            ne,
            ng,
            rank,
            links,
            plan: SpatialFactor::new(pattern),
            ends,
            buses,
            lines,
            ang_bounds,
            gen_spec,
            load,
            nc,
            gen_to_cpl,
            cpl_gens,
            cpl_deltas,
            n_ubus,
            cpl_to_ubus,
            bus: vec![[0.0; 6]; nb],
            gen: vec![[0.0; 4]; ng],
            thermal: vec![[0.0; 2]; ne],
            angle_dual: vec![0.0; ne],
            ramp_dual: vec![0.0; nc],
            box_path: vec![[Pair::default(); 2]; nb],
            gen_path: vec![[Pair::default(); 2]; ng],
            line_path: vec![[Interior::default(); 2]; ne],
            angle_path: vec![Pair::default(); ne],
            ramp_path: vec![Pair::default(); nc],
            raw_stat: vec![[0.0; 2]; nb],
            raw_pf: vec![[0.0; 2]; nb],
            thermal_jac: vec![[[0.0; 4]; 2]; ne],
            gen_step: vec![[GenLocalStep::default(); 2]; ng],
            cpl_step: vec![CoupledLocalStep::default(); nc],
            rhs_buf: vec![[0.0; 4]; nb],
            w_vec: vec![[0.0; 4]; nb],
            y_vec: vec![[0.0; 4]; nb],
            schur_s: vec![0.0; nc * nc],
            schur_g: vec![0.0; nc],
            step: [1.; 2],
            factored: false,
            extra_p: 0.0,
            last_kkt: f64::INFINITY,
        }
    }

    fn init(&mut self, seed: &StartPoint, base: &StartPoint, push: f64, mu_init: f64) {
        for i in 0..self.nb {
            let [_, _, vmin, vmax, amin, amax] = self.buses[i];
            let mut x = seed.bus[i];
            if !self.is_base {
                x[2..].fill(0.);
            }
            self.bus[i] = x;
            self.box_path[i][0].init(x[0], vmin, vmax, x[4], push, mu_init);
            self.box_path[i][1].init(x[1], amin, amax, x[5], push, mu_init);
        }
        for g in 0..self.ng {
            let spec = self.gen_spec[g];
            let c = self.gen_to_cpl[g];
            let tied = !self.is_base && c >= 0 && self.cpl_deltas[c as usize] == 0.0;
            let mut x = seed.gen[g];
            if !self.is_base {
                x[2..].fill(0.);
            }
            if tied {
                x[0] = base.gen[g][0];
            }
            self.gen[g] = x;
            if !tied {
                self.gen_path[g][0].init(x[0], spec[1], spec[2], x[2], push, mu_init);
            } else {
                self.gen_path[g][0] = Pair::default();
            }
            self.gen_path[g][1].init(x[1], spec[3], spec[4], x[3], push, mu_init);
        }
        for e in 0..self.ne {
            self.thermal[e] = if self.is_base {
                seed.thermal[e]
            } else {
                [0.; 2]
            };
            self.angle_dual[e] = if self.is_base { seed.angle[e][2] } else { 0. };
            let [a, b] = self.ends[e];
            let diff = self.bus[a][1] - self.bus[b][1];
            let (sin, cos) = diff.sin_cos();
            let l = self.lines[e];
            let limit = l[8];
            for side in 0..2 {
                if limit.is_finite() {
                    let (i, j, s) = if side == 0 { (a, b, sin) } else { (b, a, -sin) };
                    let vi = self.bus[i][0];
                    let vj = self.bus[j][0];
                    let z = 4 * side;
                    let p = vi * (l[z] * vi + vj * (l[z + 2] * cos + l[z + 3] * s));
                    let q = vi * (-l[z + 1] * vi + vj * (l[z + 2] * s - l[z + 3] * cos));
                    self.line_path[e][side].init(
                        limit - (p * p + q * q),
                        self.thermal[e][side],
                        push.min(0.25 * limit).max(1e-3),
                        mu_init,
                    );
                } else {
                    self.line_path[e][side].active = false;
                }
            }
            let [lo, hi] = self.ang_bounds[e];
            self.angle_path[e].init(diff, lo, hi, self.angle_dual[e], push, mu_init);
        }
        if !self.is_base {
            for c in 0..self.nc {
                self.ramp_dual[c] = 0.0;
                let delta = self.cpl_deltas[c];
                if delta > 0.0 {
                    let g = self.cpl_gens[c];
                    let diff = self.gen[g][0] - base.gen[g][0];
                    let rpush = push.min(0.5 * delta).max(1e-4);
                    self.ramp_path[c].init(diff, -delta, delta, 0.0, rpush, mu_init);
                } else {
                    self.ramp_path[c] = Pair::default();
                }
            }
        }
        self.extra_p = 0.;
    }

    /// Assemble K_k matrix, predictor RHS, coupling entries, and evaluate local KKT error.
    /// base_pg: slice of length nc containing current Pg_0[c] (from base scenario).
    fn assemble_aff(&mut self, base_pg: &[f64], reg_p: f64, reg_d: f64) -> f64 {
        let (diags, off) = self.plan.coefficients();
        diags.fill(ZERO);
        off.fill(ZERO);
        self.rhs_buf.fill([0.0; 4]);
        let mut err = 0.0_f64;

        // 1. Buses (shunts + V,theta boxes)
        for i in 0..self.nb {
            let [v, theta, lp, lq, mv, mt] = self.bus[i];
            let [gs, bs, vmin, vmax, amin, amax] = self.buses[i];
            let pi = self.rank[i];
            let bv = self.box_path[i][0].linearize_aff(v, vmin, vmax, mv);
            let ba = self.box_path[i][1].linearize_aff(theta, amin, amax, mt);
            let dv = 2.0 * (bs * lq - gs * lp);
            let diag = &mut diags[pi];
            diag[0][0] = reg_p + bv.slope + dv;
            diag[1][1] = reg_p + ba.slope;
            diag[2][2] = -reg_d;
            diag[3][3] = -reg_d;
            diag[0][2] = -2.0 * gs * v;
            diag[2][0] = diag[0][2];
            diag[0][3] = 2.0 * bs * v;
            diag[3][0] = diag[0][3];

            self.raw_stat[i] = [dv * v, 0.0];
            self.raw_pf[i] = [
                -(self.load[i][0] + gs * v * v),
                -(self.load[i][1] - bs * v * v),
            ];
            self.rhs_buf[pi] = [-dv * v - bv.base, -ba.base, 0.0, 0.0];

            // Box complementarity & feasibility
            if (vmax - vmin).abs() <= 1e-12 {
                err = err.max((v - vmin).abs());
            } else {
                err = err
                    .max(fb_ncp(vmax - v, mv.max(0.0)))
                    .max(fb_ncp(v - vmin, (-mv).max(0.0)));
            }
            if amin.is_finite() && amax.is_finite() {
                if (amax - amin).abs() <= 1e-12 {
                    err = err.max((theta - amin).abs());
                } else {
                    err = err
                        .max(fb_ncp(amax - theta, mt.max(0.0)))
                        .max(fb_ncp(theta - amin, (-mt).max(0.0)));
                }
            }
        }

        // 2. Branches (flows, thermal limits, angle differences)
        for e in 0..self.ne {
            let [a, b] = self.ends[e];
            let pa = self.rank[a];
            let pb = self.rank[b];

            // Angle difference limit
            let [alo, ahi] = self.ang_bounds[e];
            let delta = self.bus[a][1] - self.bus[b][1];
            let gamma = self.angle_dual[e];
            let h_ang = self.angle_path[e].linearize_aff(delta, alo, ahi, gamma);
            err = err
                .max(fb_ncp(ahi - delta, gamma.max(0.0)))
                .max(fb_ncp(delta - alo, (-gamma).max(0.0)));
            self.raw_stat[a][1] += gamma;
            self.raw_stat[b][1] -= gamma;
            self.rhs_buf[pa][1] -= h_ang.base;
            self.rhs_buf[pb][1] += h_ang.base;
            diags[pa][1][1] += h_ang.slope;
            diags[pb][1][1] += h_ang.slope;
            off[self.links[e]][1][1] -= h_ang.slope;

            // Terminal P, Q flows and thermal limits
            let (sin, cos) = delta.sin_cos();
            let line = self.lines[e];
            let limit = line[8];
            for side in 0..2 {
                let (i, j, pi, pj, s) = if side == 0 {
                    (a, b, pa, pb, sin)
                } else {
                    (b, a, pb, pa, -sin)
                };
                let [p, q] = terminal_flows(self.bus[i][0], self.bus[j][0], &line, side, s, cos);
                let mu = self.thermal[e][side];
                let power = p.value * p.value + q.value * q.value;
                let bound = if limit.is_finite() {
                    let prox = (1e-3_f64).min(1e-4 * limit) / mu.max(1.0);
                    err = err.max(fb_ncp(limit - power, mu)).max(-mu);
                    if power > limit {
                        err = err.max(power.sqrt() - limit.sqrt());
                    }
                    self.line_path[e][side].linearize_aff(limit - power, prox)
                } else {
                    Bound::default()
                };
                let mut jac = [0.0; 4];
                for r in 0..4 {
                    jac[r] = 2.0 * (p.value * p.jac[r] + q.value * q.jac[r]);
                }
                self.thermal_jac[e][side] = jac;

                let lp = self.bus[i][2];
                let lq = self.bus[i][3];
                let mut h = ZERO;
                for r in 0..4 {
                    let (t, pt) = if r < 2 { (i, pi) } else { (j, pj) };
                    let grad = -lp * p.jac[r] - lq * q.jac[r];
                    self.raw_stat[t][r % 2] += grad;
                    self.rhs_buf[pt][r % 2] -= grad + bound.base * jac[r];
                    for k in 0..4 {
                        h[r][k] = -lp * p.hess[r][k] - lq * q.hess[r][k];
                        if mu != 0.0 || bound.slope != 0.0 {
                            h[r][k] += bound.slope * jac[r] * jac[k]
                                + 2.0
                                    * mu
                                    * (p.value * p.hess[r][k]
                                        + q.value * q.hess[r][k]
                                        + p.jac[r] * p.jac[k]
                                        + q.jac[r] * q.jac[k]);
                        }
                    }
                }
                self.raw_pf[i][0] -= p.value;
                self.raw_pf[i][1] -= q.value;
                for (u, fl) in [p, q].iter().enumerate() {
                    for r in 0..2 {
                        let diag = &mut diags[pi];
                        diag[r][u + 2] -= fl.jac[r];
                        diag[u + 2][r] -= fl.jac[r];
                        let cross = &mut off[self.links[e]];
                        if pi < pj {
                            cross[r][u + 2] -= fl.jac[r + 2];
                        } else {
                            cross[u + 2][r] -= fl.jac[r + 2];
                        }
                        diags[pi][u][r] += h[u][r];
                        diags[pj][u][r] += h[u + 2][r + 2];
                        off[self.links[e]][u][r] += if pi < pj { h[u + 2][r] } else { h[u][r + 2] };
                    }
                }
            }
        }

        // Exact bus stationarity residual check (include thermal mu * jac + box duals)
        let mut bus_stat = self.raw_stat.clone();
        for e in 0..self.ne {
            let [a, b] = self.ends[e];
            for side in 0..2 {
                let mu = self.thermal[e][side];
                if mu != 0.0 {
                    let jac = self.thermal_jac[e][side];
                    let (i, j) = if side == 0 { (a, b) } else { (b, a) };
                    bus_stat[i][0] += mu * jac[0];
                    bus_stat[i][1] += mu * jac[1];
                    bus_stat[j][0] += mu * jac[2];
                    bus_stat[j][1] += mu * jac[3];
                }
            }
        }
        for i in 0..self.nb {
            let [_, _, _, _, mv, mt] = self.bus[i];
            let [_, _, vmin, vmax, amin, amax] = self.buses[i];
            if (vmax - vmin).abs() > 1e-12 {
                err = err.max((bus_stat[i][0] + mv).abs());
            }
            if !amin.is_finite() || !amax.is_finite() || (amax - amin).abs() > 1e-12 {
                err = err.max((bus_stat[i][1] + mt).abs());
            }
        }

        // 3. Generators (local elimination of Q_g and uncoupled P_g; border coupling for cpl P_g)
        for g in 0..self.ng {
            let spec = self.gen_spec[g];
            let i = spec[0] as usize;
            let pi = self.rank[i];
            let c_idx = self.gen_to_cpl[g];

            // Reactive power Q_g (always local)
            {
                let xq = self.gen[g][1];
                let zq = self.gen[g][3];
                let qlo = spec[3];
                let qhi = spec[4];
                let bq = self.gen_path[g][1].linearize_aff(xq, qlo, qhi, zq);
                let grad = self.bus[i][3];
                if (qhi - qlo).abs() <= 1e-12 {
                    err = err.max((xq - qlo).abs());
                } else {
                    err = err
                        .max((grad + zq).abs())
                        .max(fb_ncp(qhi - xq, zq.max(0.0)))
                        .max(fb_ncp(xq - qlo, (-zq).max(0.0)));
                }
                let inv = (reg_p + bq.slope).recip();
                let r_aff = -(grad + bq.base) * inv;
                self.gen_step[g][1] = GenLocalStep {
                    grad_no_box: grad,
                    inv,
                    r_aff,
                    r_cor: r_aff,
                };
                self.raw_pf[i][1] += xq;
                diags[pi][3][3] -= inv;
            }

            // Active power P_g
            let xp = self.gen[g][0];
            let zp = self.gen[g][2];
            let plo = spec[1];
            let phi = spec[2];
            self.raw_pf[i][0] += xp;

            if c_idx < 0 {
                // Uncoupled generator (eliminated locally inside K_k)
                let bp = self.gen_path[g][0].linearize_aff(xp, plo, phi, zp);
                let (c2, c1) = if self.is_base {
                    (2.0 * spec[5], spec[6])
                } else {
                    (0.0, 0.0)
                };
                let grad = c2 * xp + c1 + self.bus[i][2];
                if (phi - plo).abs() <= 1e-12 {
                    err = err.max((xp - plo).abs());
                } else {
                    err = err
                        .max((grad + zp).abs())
                        .max(fb_ncp(phi - xp, zp.max(0.0)))
                        .max(fb_ncp(xp - plo, (-zp).max(0.0)));
                }
                let inv = (c2 + reg_p + bp.slope).recip();
                let r_aff = -(grad + bp.base) * inv;
                self.gen_step[g][0] = GenLocalStep {
                    grad_no_box: grad,
                    inv,
                    r_aff,
                    r_cor: r_aff,
                };
                diags[pi][2][2] -= inv;
            } else {
                let c = c_idx as usize;
                let delta = self.cpl_deltas[c];
                if self.is_base {
                    // Keep the coupled active powers as border variables.
                    let bp = self.gen_path[g][0].linearize_aff(xp, plo, phi, zp);
                    let c2 = 2.0 * spec[5];
                    let w0 = c2 + reg_p + bp.slope;
                    let grad = c2 * xp + spec[6] + self.bus[i][2];
                    err = err
                        .max(fb_ncp(phi - xp, zp.max(0.0)))
                        .max(fb_ncp(xp - plo, (-zp).max(0.0)));
                    self.gen_step[g][0] = GenLocalStep {
                        grad_no_box: grad,
                        inv: w0, // store W_0[c] here for border & Schur
                        r_aff: bp.base,
                        r_cor: bp.base,
                    };
                    self.cpl_step[c] = CoupledLocalStep {
                        sigma: w0,
                        inv_d: 0.,
                        eta: 1.0,
                        tau: 0.0,
                        r_aff: 0.0,
                        r_cor: 0.0,
                        border_rhs_aff: 0.0,
                        border_rhs_cor: 0.0,
                    };
                } else if delta == 0.0 {
                    // Preventive contingency: P_{g,k} == P_{g,0}, exact equality
                    let p0 = base_pg[c];
                    let mismatch = p0 - xp;
                    err = err.max(mismatch.abs());
                    self.cpl_step[c] = CoupledLocalStep {
                        sigma: 0.0,
                        inv_d: 0.0,
                        eta: 1.0,
                        tau: 0.0,
                        r_aff: mismatch,
                        r_cor: mismatch,
                        border_rhs_aff: -self.bus[i][2],
                        border_rhs_cor: -self.bus[i][2],
                    };
                } else {
                    // Ramp-bounded corrective contingency: -delta <= P_{g,k} - P_{g,0} <= delta
                    let p0 = base_pg[c];
                    let diff = xp - p0;
                    let pi_r = self.ramp_dual[c];
                    let bp = self.gen_path[g][0].linearize_aff(xp, plo, phi, zp);
                    let br = self.ramp_path[c].linearize_aff(diff, -delta, delta, pi_r);
                    let grad = self.bus[i][2];
                    err = err
                        .max((grad + zp + pi_r).abs())
                        .max(fb_ncp(phi - xp, zp.max(0.0)))
                        .max(fb_ncp(xp - plo, (-zp).max(0.0)))
                        .max(fb_ncp(delta - diff, pi_r.max(0.0)))
                        .max(fb_ncp(diff + delta, (-pi_r).max(0.0)));
                    let d_val = reg_p + bp.slope + br.slope;
                    let inv_d = d_val.recip();
                    let eta = br.slope * inv_d;
                    let tau = br.slope * (1.0 - eta);
                    let q_aff = grad + bp.base + br.base;
                    let r_aff = -q_aff * inv_d;
                    let border_rhs_aff = br.base + br.slope * r_aff;
                    self.gen_step[g][0] = GenLocalStep {
                        grad_no_box: grad,
                        inv: inv_d,
                        r_aff,
                        r_cor: r_aff,
                    };
                    self.cpl_step[c] = CoupledLocalStep {
                        sigma: br.slope,
                        inv_d,
                        eta,
                        tau,
                        r_aff,
                        r_cor: r_aff,
                        border_rhs_aff,
                        border_rhs_cor: border_rhs_aff,
                    };
                    diags[pi][2][2] -= inv_d;
                }
            }
        }

        // 4. Power balance residuals into rhs_buf[pi][2..4]
        for i in 0..self.nb {
            let pi = self.rank[i];
            let hp = self.raw_pf[i][0];
            let hq = self.raw_pf[i][1];
            err = err.max(hp.abs()).max(hq.abs());
            self.rhs_buf[pi][2] = -hp;
            self.rhs_buf[pi][3] = -hq;
        }
        for g in 0..self.ng {
            let i = self.gen_spec[g][0] as usize;
            let pi = self.rank[i];
            self.rhs_buf[pi][3] -= self.gen_step[g][1].r_aff;
            let c_idx = self.gen_to_cpl[g];
            if c_idx < 0 {
                self.rhs_buf[pi][2] -= self.gen_step[g][0].r_aff;
            } else if !self.is_base {
                self.rhs_buf[pi][2] -= self.cpl_step[c_idx as usize].r_aff;
            }
        }

        if !self
            .bus
            .iter()
            .flatten()
            .chain(self.gen.iter().flatten())
            .chain(self.thermal.iter().flatten())
            .chain(&self.angle_dual)
            .chain(&self.ramp_dual)
            .chain(self.raw_pf.iter().flatten())
            .all(|v| v.is_finite())
        {
            err = f64::INFINITY;
        }
        self.last_kkt = err;
        err
    }

    fn factor_and_schur(&mut self, local_inertia: bool, extra_p: f64, extra_d: f64) -> bool {
        self.extra_p = extra_p;
        if extra_p != 0. || extra_d != 0. {
            let (diag, _) = self.plan.coefficients();
            for d in diag {
                d[0][0] += extra_p;
                d[1][1] += extra_p;
                d[2][2] -= extra_d;
                d[3][3] -= extra_d;
            }
        }
        if !self
            .plan
            .factor(&self.rhs_buf, &mut self.w_vec, local_inertia)
        {
            return false;
        }
        let transfers = self.plan.extract();
        let nc = self.nc;
        for a in 0..nc {
            let pa = self.rank[self.gen_spec[self.cpl_gens[a]][0] as usize];
            let eta_a = self.cpl_step[a].eta;
            self.schur_g[a] = eta_a * self.w_vec[pa][2];
            let row = self.cpl_to_ubus[a] * self.n_ubus;
            for b in 0..=a {
                let v = eta_a * self.cpl_step[b].eta * transfers[row + self.cpl_to_ubus[b]];
                self.schur_s[a * nc + b] = v;
                self.schur_s[b * nc + a] = v;
            }
        }
        true
    }

    /// Solve K y = r - B u with the spatial factors already in memory.
    fn backsub(&mut self, u: &[f64]) {
        self.y_vec.copy_from_slice(&self.rhs_buf);
        for c in 0..self.nc {
            let p = self.rank[self.gen_spec[self.cpl_gens[c]][0] as usize];
            self.y_vec[p][2] -= self.cpl_step[c].eta * u[c];
        }
        self.plan.solve(&mut self.y_vec);
    }

    fn direction_aff(&mut self, u: &[f64]) -> [f64; 2] {
        let mut step = [1.0_f64, 1.0_f64];
        for i in 0..self.nb {
            let pi = self.rank[i];
            let d = self.y_vec[pi];
            self.box_path[i][0].direction_aff(d[0], &mut step);
            self.box_path[i][1].direction_aff(d[1], &mut step);
        }
        for g in 0..self.ng {
            let i = self.gen_spec[g][0] as usize;
            let pi = self.rank[i];
            let d = self.y_vec[pi];
            // Q_g
            let sq = self.gen_step[g][1];
            let dq = sq.r_aff - sq.inv * d[3];
            self.gen_path[g][1].direction_aff(dq, &mut step);
            // P_g
            let c_idx = self.gen_to_cpl[g];
            if c_idx < 0 {
                let sp = self.gen_step[g][0];
                let dp = sp.r_aff - sp.inv * d[2];
                self.gen_path[g][0].direction_aff(dp, &mut step);
            } else {
                let c = c_idx as usize;
                let uc = u[c];
                if self.is_base {
                    self.gen_path[g][0].direction_aff(uc, &mut step);
                } else if self.cpl_deltas[c] > 0.0 {
                    let cs = self.cpl_step[c];
                    let dp = cs.r_aff - cs.inv_d * d[2] + cs.eta * uc;
                    self.gen_path[g][0].direction_aff(dp, &mut step);
                    self.ramp_path[c].direction_aff(dp - uc, &mut step);
                }
            }
        }
        for e in 0..self.ne {
            let [a, b] = self.ends[e];
            let da = self.y_vec[self.rank[a]];
            let db = self.y_vec[self.rank[b]];
            self.angle_path[e].direction_aff(da[1] - db[1], &mut step);
            if self.lines[e][8].is_finite() {
                for side in 0..2 {
                    let jac = self.thermal_jac[e][side];
                    let (di, dj) = if side == 0 { (da, db) } else { (db, da) };
                    let dpow = jac[0] * di[0] + jac[1] * di[1] + jac[2] * dj[0] + jac[3] * dj[1];
                    self.line_path[e][side].direction_aff(dpow, &mut step);
                }
            }
        }
        step
    }

    fn complementarity_stats(&self, aff_step: [f64; 2]) -> (f64, f64, usize) {
        let mut s_cur = 0.0;
        let mut s_aff = 0.0;
        let mut cnt = 0usize;
        let mut add = |t: (f64, f64, usize)| {
            s_cur += t.0;
            s_aff += t.1;
            cnt += t.2;
        };
        for i in 0..self.nb {
            add(self.box_path[i][0].comp_pair(aff_step));
            add(self.box_path[i][1].comp_pair(aff_step));
        }
        for g in 0..self.ng {
            add(self.gen_path[g][0].comp_pair(aff_step));
            add(self.gen_path[g][1].comp_pair(aff_step));
        }
        for e in 0..self.ne {
            add(self.angle_path[e].comp_pair(aff_step));
            add(self.line_path[e][0].comp_pair(aff_step));
            add(self.line_path[e][1].comp_pair(aff_step));
        }
        if !self.is_base {
            for c in 0..self.nc {
                if self.cpl_deltas[c] > 0.0 {
                    add(self.ramp_path[c].comp_pair(aff_step));
                }
            }
        }
        (s_cur, s_aff, cnt)
    }

    /// Build Mehrotra Corrector RHS and solve w_k^{cor} = K_k^{-1} r_k^{cor} reusing factored K_k!
    fn solve_cor_rhs(&mut self, target: f64, use_mcc: bool, condensed: bool) {
        for i in 0..self.nb {
            let pi = self.rank[i];
            let bv = self.box_path[i][0].linearize_cor(target, use_mcc);
            let ba = self.box_path[i][1].linearize_cor(target, use_mcc);
            self.rhs_buf[pi][0] = -self.raw_stat[i][0] - bv.base;
            self.rhs_buf[pi][1] = -self.raw_stat[i][1] - ba.base;
            self.rhs_buf[pi][2] = -self.raw_pf[i][0];
            self.rhs_buf[pi][3] = -self.raw_pf[i][1];
        }
        for e in 0..self.ne {
            let [a, b] = self.ends[e];
            let pa = self.rank[a];
            let pb = self.rank[b];
            let h_ang = self.angle_path[e].linearize_cor(target, use_mcc);
            // Note: raw_stat already includes current gamma; remove gamma and add h_ang.base!
            let gamma = self.angle_dual[e];
            self.rhs_buf[pa][1] -= h_ang.base - gamma;
            self.rhs_buf[pb][1] += h_ang.base - gamma;
            if self.lines[e][8].is_finite() {
                for side in 0..2 {
                    let bnd = self.line_path[e][side].linearize_cor(target, use_mcc);
                    let jac = self.thermal_jac[e][side];
                    let (pi, pj) = if side == 0 { (pa, pb) } else { (pb, pa) };
                    self.rhs_buf[pi][0] -= bnd.base * jac[0];
                    self.rhs_buf[pi][1] -= bnd.base * jac[1];
                    self.rhs_buf[pj][0] -= bnd.base * jac[2];
                    self.rhs_buf[pj][1] -= bnd.base * jac[3];
                }
            }
        }
        for g in 0..self.ng {
            let i = self.gen_spec[g][0] as usize;
            let pi = self.rank[i];
            // Q_g
            let bq = self.gen_path[g][1].linearize_cor(target, use_mcc);
            let r_q = -(self.gen_step[g][1].grad_no_box + bq.base) * self.gen_step[g][1].inv;
            self.gen_step[g][1].r_cor = r_q;
            self.rhs_buf[pi][3] -= r_q;

            // P_g
            let c_idx = self.gen_to_cpl[g];
            if c_idx < 0 {
                let bp = self.gen_path[g][0].linearize_cor(target, use_mcc);
                let r_p = -(self.gen_step[g][0].grad_no_box + bp.base) * self.gen_step[g][0].inv;
                self.gen_step[g][0].r_cor = r_p;
                self.rhs_buf[pi][2] -= r_p;
            } else {
                let c = c_idx as usize;
                let delta = self.cpl_deltas[c];
                if self.is_base {
                    let bp = self.gen_path[g][0].linearize_cor(target, use_mcc);
                    self.gen_step[g][0].r_cor = bp.base;
                } else if delta == 0.0 {
                    self.rhs_buf[pi][2] -= self.cpl_step[c].r_cor;
                } else {
                    let bp = self.gen_path[g][0].linearize_cor(target, use_mcc);
                    let br = self.ramp_path[c].linearize_cor(target, use_mcc);
                    let cs = &mut self.cpl_step[c];
                    let q_cor = self.gen_step[g][0].grad_no_box + bp.base + br.base;
                    cs.r_cor = -q_cor * cs.inv_d;
                    cs.border_rhs_cor = br.base + cs.sigma * cs.r_cor;
                    self.rhs_buf[pi][2] -= cs.r_cor;
                }
            }
        }

        if !condensed {
            return;
        }
        self.w_vec.copy_from_slice(&self.rhs_buf);
        self.plan.solve(&mut self.w_vec);
        for a in 0..self.nc {
            let ba = self.gen_spec[self.cpl_gens[a]][0] as usize;
            let pa = self.rank[ba];
            self.schur_g[a] = self.cpl_step[a].eta * self.w_vec[pa][2];
        }
    }

    fn direction_cor(
        &mut self,
        u: &[f64],
        target: f64,
        use_mcc: bool,
        tau_ftb: f64,
        tight: bool,
    ) -> [f64; 2] {
        let mut step = [1.0_f64, 1.0_f64];
        let mut max_dv = 0.0_f64;
        let mut max_da = 0.0_f64;
        for i in 0..self.nb {
            let pi = self.rank[i];
            let d = self.y_vec[pi];
            max_dv = max_dv.max(d[0].abs());
            max_da = max_da.max(d[1].abs());
            self.box_path[i][0].direction_cor(d[0], target, use_mcc, tau_ftb, &mut step);
            self.box_path[i][1].direction_cor(d[1], target, use_mcc, tau_ftb, &mut step);
        }
        let cap = if tight { 0.05 } else { 0.3 };
        if max_dv > cap {
            step[0] = step[0].min(cap / max_dv);
        }
        if max_da > 2. * cap {
            step[0] = step[0].min(2. * cap / max_da);
        }
        for g in 0..self.ng {
            let i = self.gen_spec[g][0] as usize;
            let pi = self.rank[i];
            let d = self.y_vec[pi];
            let sq = self.gen_step[g][1];
            let dq = sq.r_cor - sq.inv * d[3];
            self.gen_path[g][1].direction_cor(dq, target, use_mcc, tau_ftb, &mut step);

            let c_idx = self.gen_to_cpl[g];
            if c_idx < 0 {
                let sp = self.gen_step[g][0];
                let dp = sp.r_cor - sp.inv * d[2];
                self.gen_path[g][0].direction_cor(dp, target, use_mcc, tau_ftb, &mut step);
            } else {
                let c = c_idx as usize;
                let uc = u[c];
                if self.is_base {
                    self.gen_path[g][0].direction_cor(uc, target, use_mcc, tau_ftb, &mut step);
                } else if self.cpl_deltas[c] > 0.0 {
                    let cs = self.cpl_step[c];
                    let dp = cs.r_cor - cs.inv_d * d[2] + cs.eta * uc;
                    self.gen_path[g][0].direction_cor(dp, target, use_mcc, tau_ftb, &mut step);
                    self.ramp_path[c].direction_cor(dp - uc, target, use_mcc, tau_ftb, &mut step);
                }
            }
        }
        for e in 0..self.ne {
            let [a, b] = self.ends[e];
            let da = self.y_vec[self.rank[a]];
            let db = self.y_vec[self.rank[b]];
            self.angle_path[e].direction_cor(da[1] - db[1], target, use_mcc, tau_ftb, &mut step);
            if self.lines[e][8].is_finite() {
                for side in 0..2 {
                    let jac = self.thermal_jac[e][side];
                    let (di, dj) = if side == 0 { (da, db) } else { (db, da) };
                    let dpow = jac[0] * di[0] + jac[1] * di[1] + jac[2] * dj[0] + jac[3] * dj[1];
                    self.line_path[e][side]
                        .direction_cor(dpow, target, use_mcc, tau_ftb, &mut step);
                }
            }
        }
        step
    }

    fn advance(&mut self, u: &[f64], step: [f64; 2]) {
        for i in 0..self.nb {
            let pi = self.rank[i];
            let d = self.y_vec[pi];
            self.bus[i][0] += step[0] * d[0];
            self.bus[i][1] += step[0] * d[1];
            self.bus[i][2] += step[1] * d[2];
            self.bus[i][3] += step[1] * d[3];
            self.bus[i][4] = self.box_path[i][0].advance(step, d[0], self.bus[i][4]);
            self.bus[i][5] = self.box_path[i][1].advance(step, d[1], self.bus[i][5]);
        }
        for g in 0..self.ng {
            let i = self.gen_spec[g][0] as usize;
            let pi = self.rank[i];
            let d = self.y_vec[pi];
            let sq = self.gen_step[g][1];
            let dq = sq.r_cor - sq.inv * d[3];
            self.gen[g][1] += step[0] * dq;
            self.gen[g][3] = self.gen_path[g][1].advance(step, dq, self.gen[g][3]);

            let c_idx = self.gen_to_cpl[g];
            if c_idx < 0 {
                let sp = self.gen_step[g][0];
                let dp = sp.r_cor - sp.inv * d[2];
                self.gen[g][0] += step[0] * dp;
                self.gen[g][2] = self.gen_path[g][0].advance(step, dp, self.gen[g][2]);
            } else {
                let c = c_idx as usize;
                let uc = u[c];
                if self.is_base {
                    self.gen[g][0] += step[0] * uc;
                    self.gen[g][2] = self.gen_path[g][0].advance(step, uc, self.gen[g][2]);
                } else if self.cpl_deltas[c] == 0.0 {
                    let dp = uc + self.cpl_step[c].r_cor;
                    self.gen[g][0] += step[0] * dp;
                    self.gen[g][2] = 0.0;
                    self.ramp_dual[c] = -self.bus[i][2];
                } else {
                    let cs = self.cpl_step[c];
                    let dp = cs.r_cor - cs.inv_d * d[2] + cs.eta * uc;
                    self.gen[g][0] += step[0] * dp;
                    self.gen[g][2] = self.gen_path[g][0].advance(step, dp, self.gen[g][2]);
                    self.ramp_dual[c] = self.ramp_path[c].advance(step, dp - uc, self.ramp_dual[c]);
                }
            }
        }
        for e in 0..self.ne {
            let [a, b] = self.ends[e];
            let da = self.y_vec[self.rank[a]];
            let db = self.y_vec[self.rank[b]];
            self.angle_dual[e] =
                self.angle_path[e].advance(step, da[1] - db[1], self.angle_dual[e]);
            if self.lines[e][8].is_finite() {
                for side in 0..2 {
                    self.thermal[e][side] = self.line_path[e][side].advance(step);
                }
            }
        }
    }
}

// ============================================================================
// Block-Arrowhead Schur-Complement Coupled SCOPF Solver
// ============================================================================

pub struct ArrowheadScopf {
    scenarios: Vec<Scenario>, // 0 = base, 1..=K = contingencies
    nc: usize,
    cpl_gens: Vec<usize>,
    cpl_deltas: Vec<f64>,
    start: StartPoint,
    last_error: f64,
    locked: bool,
    try_recourse: bool,
    pool: ScenarioPool,
    schur: DenseSchur,
    schur_mat: Vec<f64>,
    schur_rhs: Vec<f64>,
    u_vec: Vec<f64>,
}

impl ArrowheadScopf {
    /// Run one IPM pass.
    /// - `coupled_safe = false` (Pass 1): fast uncoupled-step Mehrotra Predictor-Corrector
    ///   with early stall detection so non-converging stressed cases switch quickly to Pass 2.
    /// - `coupled_safe = true` (Pass 2): coupled primal/dual step damping + safeguarded
    ///   centering recovery (`sigma_rec`) for heavily constrained nonconvex corrective cases.
    /// Returns `(iters_if_converged_else_neg_iters_minus_1, final_err)`.
    fn solve_pass(
        &mut self,
        max_iter: usize,
        tol: f64,
        coupled_safe: bool,
        t_acc: &mut [f64; 6],
    ) -> (i32, f64) {
        let n_scen = self.scenarios.len();
        let nc = self.nc;
        let locked = self.locked;
        let base = &self.scenarios[0];
        let opf_seed = if locked || self.try_recourse || coupled_safe {
            self.start.dispatch(base, &base.gen_spec, tol)
        } else {
            None
        };
        let (push, mu_init) = if opf_seed.is_some() {
            (0.05, 1e-3)
        } else {
            (0.2, 0.04)
        };
        let seed = opf_seed.as_ref().unwrap_or(&self.start);
        let recourse = self.try_recourse && opf_seed.is_some();
        {
            self.pool.for_each(&mut self.scenarios, |k, s| {
                // Any feasible recourse for an optimal intact dispatch
                // gives a stationary point with zero contingency duals.
                // The coupled residual below checks all original constraints.
                let mut local = None;
                if k > 0 && recourse {
                    let mut bounds = s.gen_spec.clone();
                    for (c, &g) in s.cpl_gens.iter().enumerate() {
                        let p = seed.gen[g][0].clamp(bounds[g][1], bounds[g][2]);
                        let delta = s.cpl_deltas[c];
                        bounds[g][1] = bounds[g][1].max(p - delta);
                        bounds[g][2] = bounds[g][2].min(p + delta);
                    }
                    let mut point = StartPoint::transformer(s);
                    for (g, x) in point.gen.iter_mut().enumerate() {
                        x[0] = seed.gen[g][0];
                        x[1] = seed.gen[g][1];
                    }
                    local = point.dispatch(s, &bounds, tol);
                }
                s.init(local.as_ref().unwrap_or(seed), seed, push, mu_init);
            });
        }

        let mut base_pg = vec![0.0_f64; nc];
        let mut reg_p = 1e-6_f64;
        let reg_d = 1e-11_f64;
        let mut recover_center = false;
        let mut best_err = f64::INFINITY;
        let mut stall_iters = 0usize;
        let mut last_err = f64::INFINITY;
        let debug = std::env::var_os("AH_DEBUG").is_some();

        for iter in 0..=max_iter {
            for c in 0..nc {
                base_pg[c] = self.scenarios[0].gen[self.cpl_gens[c]][0];
            }

            // 1. Parallel assembly & local KKT check across all K+1 scenarios
            let t0 = Instant::now();
            self.pool.for_each(&mut self.scenarios, |_, s| {
                s.assemble_aff(&base_pg, reg_p, reg_d);
            });
            t_acc[0] += t0.elapsed().as_secs_f64() * 1e3;

            // Global KKT check (max over all K+1 scenarios + border stationarity)
            let mut err = 0.0_f64;
            for k in 0..n_scen {
                err = err.max(self.scenarios[k].last_kkt);
            }
            for c in 0..nc {
                let g = self.cpl_gens[c];
                let grad0 =
                    self.scenarios[0].gen_step[g][0].grad_no_box + self.scenarios[0].gen[g][2];
                let mut sum_pi = 0.0_f64;
                for k in 1..n_scen {
                    if self.cpl_deltas[c] == 0.0 {
                        let bi = self.scenarios[k].gen_spec[g][0] as usize;
                        sum_pi += -self.scenarios[k].bus[bi][2];
                    } else {
                        sum_pi += self.scenarios[k].ramp_dual[c];
                    }
                }
                err = err.max((grad0 - sum_pi).abs());
            }
            last_err = err;
            self.last_error = err;

            if !err.is_finite() || err > 1e10 {
                return (-(iter as i32) - 1, err);
            }
            if err < tol {
                // Ensure preventive ramp_dual is exact at exit
                for k in 1..n_scen {
                    for c in 0..nc {
                        if self.cpl_deltas[c] == 0.0 {
                            let g = self.cpl_gens[c];
                            let bi = self.scenarios[k].gen_spec[g][0] as usize;
                            self.scenarios[k].ramp_dual[c] = -self.scenarios[k].bus[bi][2];
                        }
                    }
                }
                return (iter as i32, err);
            }
            if iter == max_iter {
                break;
            }

            if err < 0.9 * best_err {
                best_err = err;
                stall_iters = 0;
            } else {
                stall_iters += 1;
            }

            // Reduce primal regularization cleanly as we approach the KKT solution
            if err < 1e-2 {
                reg_p = 1e-8;
            }
            if err < 1e-4 {
                reg_p = 1e-10;
            }

            // The all-preventive system has no balancing generator.
            // Reduce the extra damping as it approaches feasibility.
            let (ep, ed) = if locked && err > 1e-3 {
                (1e-3, 1e-7)
            } else if locked && err > 1e-5 {
                (0., 1e-9)
            } else {
                (0., 0.)
            };
            let t1 = Instant::now();
            self.pool.for_each(&mut self.scenarios, |_, s| {
                s.factored = s.factor_and_schur(coupled_safe && err > 1e-3, ep, ed);
            });
            t_acc[1] += t1.elapsed().as_secs_f64() * 1e3;
            let condensed = self.scenarios.iter().all(|s| s.factored);

            // The unfactored border is diagonal. Keeping the base Pg in
            // this border gives a symmetric Schur system for both directions.
            let t2 = Instant::now();
            if condensed {
                self.schur_mat.fill(0.);
                for c in 0..nc {
                    let g = self.cpl_gens[c];
                    let base = &self.scenarios[0];
                    let step = base.gen_step[g][0];
                    let mut ru = -(step.grad_no_box + step.r_aff) - base.schur_g[c];
                    let mut w = base.cpl_step[c].sigma;
                    for s in &self.scenarios[1..] {
                        w += s.cpl_step[c].tau;
                        ru += s.cpl_step[c].border_rhs_aff - s.schur_g[c];
                    }
                    self.schur_mat[c * nc + c] = w;
                    self.schur_rhs[c] = ru;
                }
                for s in &self.scenarios {
                    for (a, &b) in self.schur_mat.iter_mut().zip(&s.schur_s) {
                        *a -= b;
                    }
                }
            }
            t_acc[2] += t2.elapsed().as_secs_f64() * 1e3;
            let t3 = Instant::now();
            let mut full = None;
            if !condensed
                || !self.schur.factor(&self.schur_mat)
                || !self
                    .schur
                    .solve_checked(&self.schur_mat, &self.schur_rhs, &mut self.u_vec)
            {
                full = Augmented::factor(&self.scenarios);
                if !full
                    .as_mut()
                    .is_some_and(|f| f.solve(&mut self.scenarios, &mut self.u_vec, false))
                {
                    return (-(iter as i32) - 1, err);
                }
            }
            let condensed = full.is_none();
            t_acc[3] += t3.elapsed().as_secs_f64() * 1e3;

            // 5. Parallel back-substitution for affine predictor + max affine step lengths
            let t4 = Instant::now();
            self.pool.for_each(&mut self.scenarios, |_, s| {
                if condensed {
                    s.backsub(&self.u_vec);
                }
                s.step = s.direction_aff(&self.u_vec);
            });
            t_acc[4] += t4.elapsed().as_secs_f64() * 1e3;

            let mut aff_step = [1.0_f64, 1.0_f64];
            for s in &self.scenarios {
                let st = s.step;
                aff_step[0] = aff_step[0].min(st[0]);
                aff_step[1] = aff_step[1].min(st[1]);
            }

            // Compute Mehrotra centering target sigma * mu
            let mut comp_cur = 0.0_f64;
            let mut comp_aff = 0.0_f64;
            let mut comp_cnt = 0usize;
            for k in 0..n_scen {
                let (c0, c1, n) = self.scenarios[k].complementarity_stats(aff_step);
                comp_cur += c0;
                comp_aff += c1;
                comp_cnt += n;
            }
            let mu = if comp_cnt > 0 {
                comp_cur / (comp_cnt as f64)
            } else {
                1e-12
            };
            let mu_aff = if comp_cnt > 0 {
                comp_aff / (comp_cnt as f64)
            } else {
                1e-12
            };

            // Pass 1 early stall exit: barrier collapsed while residual remains stalled
            if !coupled_safe
                && ((iter >= 45 && stall_iters >= 25 && err > 5e-3 && mu < 1e-5 * err)
                    || (iter >= 75 && stall_iters >= 35 && mu < 1e-10))
            {
                if debug {
                    eprintln!(
                        "Pass 1 early stall exit at it={} err={:.2e} mu={:.2e}",
                        iter, err, mu
                    );
                }
                return (-(iter as i32) - 1, err);
            }

            let ratio = if mu > 1e-16 {
                (mu_aff / mu).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let sigma = if coupled_safe {
                if recover_center || (err > 1e-3 && mu < 1e-4 * err) {
                    0.80_f64
                } else {
                    let sigma_floor = if err > 1e-2 {
                        0.15
                    } else if err > 1e-4 {
                        0.02
                    } else {
                        1e-5
                    };
                    (ratio * ratio * ratio).clamp(sigma_floor, 0.80)
                }
            } else {
                (ratio * ratio * ratio).clamp(1e-5, 0.8)
            };
            let target = (sigma * mu).max(1e-14);
            let use_mcc = if coupled_safe {
                !recover_center && aff_step[0].min(aff_step[1]) > 0.15 && mu > 1e-12
            } else {
                aff_step[0].min(aff_step[1]) > 0.05 && mu > 1e-12
            };

            // Reuse the spatial and border factors for the corrector.
            let t5 = Instant::now();
            self.pool.for_each(&mut self.scenarios, |_, s| {
                s.solve_cor_rhs(target, use_mcc, condensed);
            });
            if condensed {
                for c in 0..nc {
                    let g = self.cpl_gens[c];
                    let b0_base = self.scenarios[0].gen_step[g][0].r_cor;
                    let grad0 = self.scenarios[0].gen_step[g][0].grad_no_box;
                    let mut ru = -(grad0 + b0_base);
                    for k in 1..n_scen {
                        ru += self.scenarios[k].cpl_step[c].border_rhs_cor
                            - self.scenarios[k].schur_g[c];
                    }
                    self.schur_rhs[c] = ru - self.scenarios[0].schur_g[c];
                }
            }
            if !condensed
                || !self
                    .schur
                    .solve_checked(&self.schur_mat, &self.schur_rhs, &mut self.u_vec)
            {
                if full.is_none() {
                    full = Augmented::factor(&self.scenarios);
                }
                if !full
                    .as_mut()
                    .is_some_and(|f| f.solve(&mut self.scenarios, &mut self.u_vec, true))
                {
                    return (-(iter as i32) - 1, err);
                }
            }
            let condensed = full.is_none();
            t_acc[3] += t5.elapsed().as_secs_f64() * 1e3;

            // 7. Parallel corrector back-sub, global fraction-to-boundary step, and advance
            let t6 = Instant::now();
            let tau_ftb = if coupled_safe {
                (1.0 - mu).clamp(0.99, 0.999)
            } else {
                (1.0 - mu).clamp(0.99, 0.9995)
            };
            self.pool.for_each(&mut self.scenarios, |_, s| {
                if condensed {
                    s.backsub(&self.u_vec);
                }
                s.step =
                    s.direction_cor(&self.u_vec, target, use_mcc, tau_ftb, locked && err < 0.5);
            });
            let mut step = [1.0_f64, 1.0_f64];
            for s in &self.scenarios {
                let st = s.step;
                step[0] = step[0].min(st[0]);
                step[1] = step[1].min(st[1]);
            }
            if coupled_safe {
                // Coupled primal/dual step damping + centering recovery:
                // keep primal and dual steps coupled while avoiding zero-step deadlock
                // when an active constraint deactivates.
                let min_st = step[0].min(step[1]);
                if min_st < 0.5 {
                    let cap = (2.0 * min_st).max(0.02);
                    step[0] = step[0].min(cap);
                    step[1] = step[1].min(cap);
                }
                recover_center = !recover_center && min_st < 0.06 && err > 1e-4;
            }
            if debug && (iter < 35 || iter % 10 == 0) {
                let max_ep = self
                    .scenarios
                    .iter()
                    .map(|s| s.extra_p)
                    .fold(0.0_f64, f64::max);
                eprintln!(
                    "p{} it={:3} err={:.2e} mu={:.2e} sig={:.2e} aff=[{:.2e},{:.2e}] step=[{:.2e},{:.2e}] ep={:.1e}",
                    if coupled_safe { 2 } else { 1 },
                    iter,
                    err,
                    mu,
                    sigma,
                    aff_step[0],
                    aff_step[1],
                    step[0],
                    step[1],
                    max_ep
                );
            }
            self.pool.for_each(&mut self.scenarios, |_, s| {
                s.advance(&self.u_vec, step);
            });
            t_acc[5] += t6.elapsed().as_secs_f64() * 1e3;
        }

        (-(max_iter as i32) - 1, last_err)
    }

    fn solve_internal(&mut self, max_iter: usize, tol: f64, timing_ms: &mut [f64; 7]) -> i32 {
        self.last_error = f64::INFINITY;
        if !tol.is_finite() || tol <= 0. || max_iter > i32::MAX as usize / 2 - 1 {
            return -1;
        }
        let t_total = Instant::now();
        let mut t_acc = [0.0_f64; 6];

        // Pass 1: primary fast uncoupled-step Mehrotra Predictor-Corrector (zero overhead when converged)
        let (it1, err1) = self.solve_pass(max_iter, tol, false, &mut t_acc);
        if it1 >= 0 && err1 < tol {
            timing_ms[0] = t_total.elapsed().as_secs_f64() * 1e3;
            timing_ms[1..7].copy_from_slice(&t_acc);
            return it1;
        }

        // Pass 2: automatic coupled-step damping + centering recovery fallback
        let it1_used = if it1 >= 0 { it1 } else { -it1 - 1 };
        let max_iter_p2 = max_iter.max(200);
        let (it2, _err2) = self.solve_pass(max_iter_p2, tol, true, &mut t_acc);
        timing_ms[0] = t_total.elapsed().as_secs_f64() * 1e3;
        timing_ms[1..7].copy_from_slice(&t_acc);
        if it2 >= 0 {
            it1_used + it2
        } else {
            let it2_used = -it2 - 1;
            -(it1_used + it2_used) - 1
        }
    }
}

// ============================================================================
// C FFI for ArrowheadScopf
// ============================================================================

/// Primal and dual values in the original bus, generator and active branch orders.
pub struct ScenarioSolution<'a> {
    /// Voltage magnitude, angle, P and Q multipliers, voltage and angle bound multipliers.
    pub bus: &'a [[f64; 6]],
    /// Active power, reactive power and their signed bound multipliers.
    pub generators: &'a [[f64; 4]],
    pub thermal: &'a [[f64; 2]],
    pub angle: &'a [f64],
    pub ramp: &'a [f64],
}

#[derive(Clone, Debug)]
pub struct ScopfReport {
    pub converged: bool,
    pub iterations: usize,
    pub kkt: f64,
    pub timing_ms: [f64; 7],
}

impl ArrowheadScopf {
    /// Build the intact grid and each single-line outage in original order.
    /// Use the same bus, line and generator rows as OpfSolver. An outage of
    /// -1 keeps every line. A zero ramp ties a generator to its intact Pg.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ends: &[[usize; 2]],
        bus_rows: &[[f64; 6]],
        lines: &[[f64; 9]],
        angles: &[[f64; 2]],
        generators: &[[f64; 7]],
        demand: &[[f64; 2]],
        outages: &[i64],
        emerg_mult: f64,
        coupled: &[usize],
        deltas: &[f64],
        n_threads: usize,
    ) -> Result<Self, &'static str> {
        let nb = bus_rows.len();
        let ne = ends.len();
        let nc = coupled.len();
        let k_cont = outages.len();
        if nb < 2
            || ne == 0
            || generators.is_empty()
            || lines.len() != ne
            || angles.len() != ne
            || demand.len() != nb
            || nc != deltas.len()
        {
            return Err("inconsistent scenario table dimensions");
        }
        if ends.iter().any(|&[a, b]| a >= nb || b >= nb || a == b)
            || outages.iter().any(|&e| e < -1 || e >= ne as i64)
            || !emerg_mult.is_finite()
            || emerg_mult <= 0.
        {
            return Err("invalid outage or branch endpoint");
        }
        if bus_rows
            .iter()
            .any(|b| b[..4].iter().any(|x| !x.is_finite()) || b[2] > b[3] || !(b[4] <= b[5]))
            || demand.iter().flatten().any(|x| !x.is_finite())
            || angles.iter().any(|a| !(a[0] <= a[1]))
            || lines.iter().any(|l| {
                l[..8].iter().any(|x| !x.is_finite())
                    || !(l[8] >= 0.)
                    || (l[8].is_finite() && !(l[8] * emerg_mult * emerg_mult).is_finite())
            })
        {
            return Err("invalid voltage, demand or branch data");
        }
        if generators.iter().any(|g| {
            g.iter().any(|x| !x.is_finite())
                || g[0].fract() != 0.
                || g[0] < 0.
                || g[0] >= nb as f64
                || g[1] > g[2]
                || g[3] > g[4]
        }) {
            return Err("invalid generator data");
        }
        let mut seen = vec![false; generators.len()];
        for (&g, &d) in coupled.iter().zip(deltas) {
            if g >= seen.len() || seen[g] || !d.is_finite() || d < 0. {
                return Err("invalid or duplicate coupled generator");
            }
            seen[g] = true;
        }
        let base_ends = ends.to_vec();
        let buses = bus_rows.to_vec();
        let base_lines = lines.to_vec();
        let base_ang = angles.to_vec();
        let gen_spec = generators.to_vec();
        let load = demand.to_vec();
        let cpl_gens = coupled.to_vec();
        let cpl_deltas = deltas.to_vec();
        let rank: Arc<[usize]> = fast_min_fill_and_postorder(nb, &base_ends).into();
        let ranked: Vec<_> = base_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let sym = SymbolicPlan::build(nb, &ranked);
        let links: Vec<_> = sym.branch_orig.iter().map(|&j| j as usize).collect();
        let sources: Vec<_> = cpl_gens
            .iter()
            .map(|&g| rank[gen_spec[g][0] as usize])
            .collect();
        let pattern = CompactSchur::new(sym, &sources);
        let mut scenarios = Vec::with_capacity(k_cont + 1);
        scenarios.push(Scenario::new(
            true,
            rank.clone(),
            links.clone(),
            pattern.clone(),
            base_ends.clone(),
            buses.clone(),
            base_lines.clone(),
            base_ang.clone(),
            gen_spec.clone(),
            load.clone(),
            cpl_gens.clone(),
            cpl_deltas.clone(),
        ));
        let em_sq = emerg_mult * emerg_mult;
        for &drop_e in outages {
            let mut c_ends = Vec::with_capacity(ne);
            let mut c_lines = Vec::with_capacity(ne);
            let mut c_ang = Vec::with_capacity(ne);
            for e in 0..ne {
                if drop_e >= 0 && e == drop_e as usize {
                    continue;
                }
                c_ends.push(base_ends[e]);
                let mut l = base_lines[e];
                if l[8].is_finite() {
                    l[8] *= em_sq;
                }
                c_lines.push(l);
                c_ang.push(base_ang[e]);
            }
            let mut local_links = links.clone();
            if (drop_e as usize) < ne {
                local_links.remove(drop_e as usize);
            }
            scenarios.push(Scenario::new(
                false,
                rank.clone(),
                local_links,
                pattern.clone(),
                c_ends,
                buses.clone(),
                c_lines,
                c_ang,
                gen_spec.clone(),
                load.clone(),
                cpl_gens.clone(),
                cpl_deltas.clone(),
            ));
        }

        let base = &scenarios[0];
        let start = StartPoint::transformer(base);
        let locked = k_cont > 0
            && gen_spec.iter().enumerate().all(|(g, b)| {
                let c = base.gen_to_cpl[g];
                b[1] == b[2] || (c >= 0 && cpl_deltas[c as usize] == 0.)
            });
        let try_recourse = k_cont > 0
            && !locked
            && cpl_deltas.iter().all(|&d| d > 0.)
            && !gen_spec.iter().any(|g| {
                let b = buses[g[0] as usize];
                g[1] != g[2] && b[4] == b[5]
            });
        Ok(Self {
            last_error: f64::INFINITY,
            start,
            locked,
            try_recourse,
            scenarios,
            nc,
            cpl_gens,
            cpl_deltas,
            pool: ScenarioPool::new(n_threads.min(k_cont + 1)),
            schur: DenseSchur::new(nc),
            schur_mat: vec![0.0; nc * nc],
            schur_rhs: vec![0.0; nc],
            u_vec: vec![0.0; nc],
        })
    }

    /// Solve from the original grid, including a damped recovery pass on failure.
    pub fn solve(&mut self, max_iter: usize, tol: f64) -> ScopfReport {
        let mut timing_ms = [0.; 7];
        let it = self.solve_internal(max_iter, tol, &mut timing_ms);
        ScopfReport {
            converged: it >= 0,
            iterations: if it >= 0 {
                it as usize
            } else {
                (-1 - it) as usize
            },
            kkt: self.last_error,
            timing_ms,
        }
    }

    /// The intact solution is index zero. Subsequent indices follow the outages.
    pub fn solution(&self, k: usize) -> Option<ScenarioSolution<'_>> {
        let s = self.scenarios.get(k)?;
        Some(ScenarioSolution {
            bus: &s.bus,
            generators: &s.gen,
            thermal: &s.thermal,
            angle: &s.angle_dual,
            ramp: if k == 0 { &[] } else { &s.ramp_dual },
        })
    }
}

pub unsafe fn create_arrowhead_scopf(
    nb: usize,
    ne: usize,
    ng: usize,
    k_cont: usize,
    ends_ptr: *const [usize; 2],
    buses_ptr: *const [f64; 6],
    lines_ptr: *const [f64; 9],
    ang_bounds_ptr: *const [f64; 2],
    gens_ptr: *const [f64; 7],
    load_ptr: *const [f64; 2],
    outage_edge_ptr: *const i64, // length k_cont: branch index dropped in contingency k (-1 = none)
    emerg_mult: f64,             // emergency rating multiplier for contingencies (e.g. 1.0)
    nc: usize,
    cpl_gens_ptr: *const usize,
    cpl_deltas_ptr: *const f64,
    n_threads: usize,
) -> *mut ArrowheadScopf {
    let outages = if k_cont > 0 {
        slice::from_raw_parts(outage_edge_ptr, k_cont)
    } else {
        &[]
    };
    let coupled = if nc > 0 {
        slice::from_raw_parts(cpl_gens_ptr, nc)
    } else {
        &[]
    };
    let deltas = if nc > 0 {
        slice::from_raw_parts(cpl_deltas_ptr, nc)
    } else {
        &[]
    };
    match ArrowheadScopf::new(
        slice::from_raw_parts(ends_ptr, ne),
        slice::from_raw_parts(buses_ptr, nb),
        slice::from_raw_parts(lines_ptr, ne),
        slice::from_raw_parts(ang_bounds_ptr, ne),
        slice::from_raw_parts(gens_ptr, ng),
        slice::from_raw_parts(load_ptr, nb),
        outages,
        emerg_mult,
        coupled,
        deltas,
        n_threads,
    ) {
        Ok(solver) => Box::into_raw(Box::new(solver)),
        Err(_) => std::ptr::null_mut(),
    }
}

pub unsafe fn destroy_arrowhead_scopf(ptr: *mut ArrowheadScopf) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

pub unsafe fn solve_arrowhead_scopf(
    ptr: *mut ArrowheadScopf,
    max_iter: usize,
    tol: f64,
    // Outputs (caller allocates):
    // bus_out: (K+1) * nb * 6
    // gen_out: (K+1) * ng * 4
    // thermal_out: total_active_edges * 2
    // angle_out: total_active_edges
    // ramp_out: K * nc
    // timing_out: 7 f64s [total_ms, asm_ms, fac_ms, sbuild_ms, ssolve_ms, bsub_ms, step_ms]
    bus_out: *mut [f64; 6],
    gen_out: *mut [f64; 4],
    thermal_out: *mut [f64; 2],
    angle_out: *mut f64,
    ramp_out: *mut f64,
    timing_out: *mut f64,
) -> i32 {
    let solver = &mut *ptr;
    if solver.scenarios.len() > 1 && solver.nc != 0 && ramp_out.is_null() {
        return -1;
    }
    let mut timing = [0.0_f64; 7];
    let iters = solver.solve_internal(max_iter, tol, &mut timing);

    let mut bus_off = 0usize;
    let mut gen_off = 0usize;
    let mut edge_off = 0usize;
    let mut ramp_off = 0usize;
    for (k, s) in solver.scenarios.iter().enumerate() {
        slice::from_raw_parts_mut(bus_out.add(bus_off), s.nb).copy_from_slice(&s.bus);
        bus_off += s.nb;
        slice::from_raw_parts_mut(gen_out.add(gen_off), s.ng).copy_from_slice(&s.gen);
        gen_off += s.ng;
        slice::from_raw_parts_mut(thermal_out.add(edge_off), s.ne).copy_from_slice(&s.thermal);
        slice::from_raw_parts_mut(angle_out.add(edge_off), s.ne).copy_from_slice(&s.angle_dual);
        edge_off += s.ne;
        if k > 0 && solver.nc > 0 {
            slice::from_raw_parts_mut(ramp_out.add(ramp_off), solver.nc)
                .copy_from_slice(&s.ramp_dual);
            ramp_off += solver.nc;
        }
    }
    slice::from_raw_parts_mut(timing_out, 7).copy_from_slice(&timing);
    iters
}
