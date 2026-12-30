//! Independent float64 complex-polar KKT & elastic TCRP auditor for AC-OPF.
//!
//! Uses direct polar branch flow evaluations completely independent of the IPM solver
//! derivatives to certify primal feasibility, dual stationarity, Fischer-Burmeister
//! complementarity, and exact generation + TCRP penalty costs.

use crate::types::KktAuditReport;

// Evaluate v * (a*v + w*(b*cos(d) + h*sin(d))). On a short
// branch a and b can be large and nearly opposite. Keep both the
// round-off from b*w and the small angular contribution, which can
// disappear if cos(d) is rounded to one before the admittance product.
#[inline]
fn terminal_component(v: f64, w: f64, a: f64, b: f64, h: f64, cm1: f64, sd: f64) -> f64 {
    let bw = b * w;
    let same_angle = a.mul_add(v, bw) + b.mul_add(w, -bw);
    v * b.mul_add(cm1, h * sd).mul_add(w, same_angle)
}

pub(crate) fn valid_interval(lo: f64, hi: f64) -> bool {
    lo <= hi && lo < f64::INFINITY && hi > f64::NEG_INFINITY
}

#[inline]
pub(crate) fn product_difference(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let cd = c * d;
    a.mul_add(b, -cd) + (-c).mul_add(d, cd)
}

// Preserve small nodal terms when incident branches have large, opposite
// power or gradient contributions.
#[inline]
pub(crate) fn accumulate(sum: &mut f64, tail: &mut f64, value: f64) {
    let next = *sum + value;
    *tail += if sum.abs() >= value.abs() {
        (*sum - next) + value
    } else {
        (value - next) + *sum
    };
    *sum = next;
}

/// Cancellation-free Fischer-Burmeister NCP residual `|u + v - hypot(u, v)|`.
#[inline]
pub fn fb_scalar(u: f64, v: f64) -> f64 {
    if u.is_nan() || v.is_nan() {
        return f64::INFINITY;
    }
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

/// Independent float64 audit of an AC-OPF solution (hard or 2-tier elastic TCRP).
///
/// All arrays are in ORIGINAL (unranked) bus/branch/generator indexing:
/// - `ends`: `[m][2]` = `[f_bus, t_bus]`
/// - `buses`: `[n][6]` = `[gs, bs, vmin, vmax, amin, amax]` (`amin == amax == 0.0` for slack bus)
/// - `lines`: `[m][9]` = `[Gff, Bff, Gft, Bft, Gtt, Btt, Gtf, Btf, rate_sq]` (`rate_sq = inf` if unrated)
/// - `angle_bounds`: `[m][2]` = `[amin_rad, amax_rad]`
/// - `gens`: `[g][8]` = `[bus, pmin, pmax, qmin, qmax, c2_raw, c1_raw, c0_raw]`
/// - `load`: `[n][2]` = `[pd, qd]`
/// - `bus_sol`: `[n][6]` = `[vm, va, lp, lq, mv, ma]`
/// - `gen_sol`: `[g][4]` = `[pg, qg, mp, mq]`
/// - `thermal_sol`: `[m][2]` = `[mu_sf, mu_st]`
/// - `angle_dual`: `[m]`
/// - `thermal_tcrp`: optional `[m][3]` = `[w1_pu, c1_scaled, c2_scaled]` (`c1 = inf` if hard)
/// - `thermal_slacks`: optional `[m][4]` = `[s1, s2, m1, m2]`
/// - `voltage_tcrp`: optional `[n][3]` = `[w1_pu, c1_scaled, c2_scaled]` (`c1 = inf` if hard)
/// - `voltage_slacks`: optional `[n][10]` = `[sL1, sL2, sU1, sU2, zL, zU, mL1, mL2, mU1, mU2]`
#[allow(clippy::too_many_arguments)]
pub fn audit_ac_opf(
    ends: &[[usize; 2]],
    buses: &[[f64; 6]],
    lines: &[[f64; 9]],
    angle_bounds: &[[f64; 2]],
    gens: &[[f64; 8]],
    cost_scale: f64,
    load: &[[f64; 2]],
    bus_sol: &[[f64; 6]],
    gen_sol: &[[f64; 4]],
    thermal_sol: &[[f64; 2]],
    angle_dual: &[f64],
    thermal_tcrp: Option<&[[f64; 3]]>,
    thermal_slacks: Option<&[[f64; 4]]>,
    voltage_tcrp: Option<&[[f64; 3]]>,
    voltage_slacks: Option<&[[f64; 10]]>,
    tol: f64,
) -> KktAuditReport {
    audit_ac_opf_ext(
        ends,
        buses,
        lines,
        angle_bounds,
        gens,
        cost_scale,
        load,
        bus_sol,
        gen_sol,
        thermal_sol,
        angle_dual,
        thermal_tcrp,
        thermal_slacks,
        voltage_tcrp,
        voltage_slacks,
        None,
        None,
        None,
        None,
        None,
        None,
        tol,
    )
}

/// Extended independent float64 KKT audit supporting elastic bus P/Q mismatch slacks and native HVDC links.
///
/// Additional optional arguments (all in ORIGINAL unranked bus/link order, matching Frozen Shared Contract):
/// - `bus_pq_tcrp`: optional `[n][6]` = `[w_p1, c_p1_scaled, c_p2_scaled, w_q1, c_q1_scaled, c_q2_scaled]`
/// - `bus_pq_slacks`: optional `[n][16]` = `[sp+1, sp+2, sp-1, sp-2, mp+1, mp+2, mp-1, mp-2, sq+1, sq+2, sq-1, sq-2, mq+1, mq+2, mq-1, mq-2]`
/// - `hvdc_ends`: optional `[n_dc][2]` = `[fr_bus, to_bus]`
/// - `hvdc_params`: optional `[n_dc][12]` = `[p_min, p_max, q_fr_min, q_fr_max, q_to_min, q_to_max, loss0, loss1, s_fr_max, s_to_max, c1_scaled, c2_scaled]`
/// - `hvdc_sol`: optional `[n_dc][6]` = `[p_dc, q_fr, q_to, m_p, m_q_fr, m_q_to]`
/// - `hvdc_aux`: optional `[n_dc][8]` = `[p_fr, p_to, p_pos, p_neg, m_ppos, m_pneg, mu_sfr, mu_sto]`
#[allow(clippy::too_many_arguments)]
pub fn audit_ac_opf_ext(
    ends: &[[usize; 2]],
    buses: &[[f64; 6]],
    lines: &[[f64; 9]],
    angle_bounds: &[[f64; 2]],
    gens: &[[f64; 8]],
    cost_scale: f64,
    load: &[[f64; 2]],
    bus_sol: &[[f64; 6]],
    gen_sol: &[[f64; 4]],
    thermal_sol: &[[f64; 2]],
    angle_dual: &[f64],
    thermal_tcrp: Option<&[[f64; 3]]>,
    thermal_slacks: Option<&[[f64; 4]]>,
    voltage_tcrp: Option<&[[f64; 3]]>,
    voltage_slacks: Option<&[[f64; 10]]>,
    bus_pq_tcrp: Option<&[[f64; 6]]>,
    bus_pq_slacks: Option<&[[f64; 16]]>,
    hvdc_ends: Option<&[[usize; 2]]>,
    hvdc_params: Option<&[[f64; 12]]>,
    hvdc_sol: Option<&[[f64; 6]]>,
    hvdc_aux: Option<&[[f64; 8]]>,
    tol: f64,
) -> KktAuditReport {
    evaluate(
        ends,
        buses,
        Branches::Admittance(lines),
        None,
        angle_bounds,
        gens,
        cost_scale,
        load,
        bus_sol,
        gen_sol,
        thermal_sol,
        angle_dual,
        thermal_tcrp,
        thermal_slacks,
        voltage_tcrp,
        voltage_slacks,
        bus_pq_tcrp,
        bus_pq_slacks,
        hvdc_ends,
        hvdc_params,
        hvdc_sol,
        hvdc_aux,
        tol,
    )
}

/// Use original pi parameters for the terminal injections. This avoids
/// burying half of a small charging susceptance in a large diagonal entry.
#[derive(Clone, Copy)]
enum Branches<'a> {
    Admittance(&'a [[f64; 9]]),
    Pi(&'a [[f64; 6]]),
}

impl Branches<'_> {
    fn len(self) -> usize {
        match self {
            Self::Admittance(rows) => rows.len(),
            Self::Pi(rows) => rows.len(),
        }
    }
}

// Avoid squaring a very small or very large impedance when forming
// 1/(r+jx). The returned components represent (g, -b) = (a/d, c/d).
pub(crate) fn series_factors(r: f64, x: f64) -> (f64, f64, f64) {
    let square = r * r + x * x;
    if square.is_normal() {
        (r, x, square)
    } else {
        let norm = r.hypot(x);
        (r / norm, x / norm, norm)
    }
}

pub(crate) fn valid_pi(row: &[f64; 6]) -> bool {
    let norm = row[0].hypot(row[1]);
    row[..5].iter().all(|v| v.is_finite())
        && norm.is_finite()
        && norm > 0.
        && row[3] >= 0.
        && row[5] >= 0.
}

pub(crate) fn valid_bus(&[gs, bs, vl, vh, al, ah]: &[f64; 6]) -> bool {
    gs.is_finite() && bs.is_finite() && valid_interval(vl, vh) && valid_interval(al, ah)
}

pub(crate) fn valid_admittance(row: &[f64; 9]) -> bool {
    row[..8].iter().all(|v| v.is_finite()) && row[8] >= 0.
}

// Subtract the tap angle before evaluating trigonometric functions. Keep
// the conversion remainder for lines carrying a large phase shift but a
// small residual series voltage drop.
pub(crate) fn series_angle(af: f64, at: f64, degrees: f64) -> f64 {
    let a = af - at;
    let v = af - a;
    let err = (af - (a + v)) + (v - at);
    let hi = std::f64::consts::PI / 180.0;
    let lo = 2.948_652_270_870_168_7e-19;
    (-degrees).mul_add(hi, a) + (err - degrees * lo)
}

fn pi_flows(row: [f64; 6], vf: f64, vt: f64, af: f64, at: f64) -> [f64; 4] {
    let [r, x, b, tau, shift, _] = row;
    let ratio = if tau == 0. { 1. } else { tau };
    let fr = vf / ratio;
    let delta = (-ratio).mul_add(vt, vf) / ratio;
    let angle = series_angle(af, at, shift);
    let (sd, cd) = angle.sin_cos();
    let loss = if cd > 0. {
        sd * sd / (1. + cd)
    } else {
        1. - cd
    };
    let (r, x, den) = series_factors(r, x);
    let (g, h) = (r / den, x / den);
    let power = |v: f64, w: f64, gap: f64, sine: f64| {
        let u = w.mul_add(loss, gap);
        let t = w * sine;
        (
            v * g.mul_add(u, h * t),
            v * (h.mul_add(u, -g * t) - 0.5 * b * v),
        )
    };
    let (pf, qf) = power(fr, vt, delta, sd);
    let (pt, qt) = power(vt, fr, -delta, -sd);
    [pf, qf, pt, qt]
}

/// Audit hard AC dispatch directly on pi records [r, x, b, tap, shift in
/// degrees, squared per-unit rating]. A zero tap means unity.
#[allow(clippy::too_many_arguments)]
pub fn audit_pi(
    ends: &[[usize; 2]],
    buses: &[[f64; 6]],
    lines: &[[f64; 6]],
    angle_bounds: &[[f64; 2]],
    gens: &[[f64; 8]],
    cost_scale: f64,
    load: &[[f64; 2]],
    bus_sol: &[[f64; 6]],
    gen_sol: &[[f64; 4]],
    thermal_sol: &[[f64; 2]],
    angle_dual: &[f64],
    tol: f64,
) -> KktAuditReport {
    if !lines.iter().all(valid_pi) {
        return KktAuditReport {
            ok: false,
            kkt: f64::INFINITY,
            ..Default::default()
        };
    }
    evaluate(
        ends,
        buses,
        Branches::Pi(lines),
        None,
        angle_bounds,
        gens,
        cost_scale,
        load,
        bus_sol,
        gen_sol,
        thermal_sol,
        angle_dual,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        tol,
    )
}

/// Recompute a hard AC point with per-terminal power and current limits.
/// Rows [a_f, b_f, a_t, b_t] use the same per-unit convention as
/// `OpfSolver::set_terminal_limits`. Inactive terminals must have zero price.
#[allow(clippy::too_many_arguments)]
pub fn audit_terminals(
    ends: &[[usize; 2]],
    buses: &[[f64; 6]],
    lines: &[[f64; 9]],
    limits: &[[f64; 4]],
    angle_bounds: &[[f64; 2]],
    gens: &[[f64; 8]],
    cost_scale: f64,
    load: &[[f64; 2]],
    bus_sol: &[[f64; 6]],
    gen_sol: &[[f64; 4]],
    thermal_sol: &[[f64; 2]],
    angle_dual: &[f64],
    tol: f64,
) -> KktAuditReport {
    evaluate(
        ends, buses, Branches::Admittance(lines), Some(limits), angle_bounds, gens, cost_scale,
        load, bus_sol, gen_sol, thermal_sol, angle_dual,
        None, None, None, None, None, None, None, None, None, None, tol,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate(
    ends: &[[usize; 2]],
    buses: &[[f64; 6]],
    lines: Branches<'_>,
    terminal_limits: Option<&[[f64; 4]]>,
    angle_bounds: &[[f64; 2]],
    gens: &[[f64; 8]],
    cost_scale: f64,
    load: &[[f64; 2]],
    bus_sol: &[[f64; 6]],
    gen_sol: &[[f64; 4]],
    thermal_sol: &[[f64; 2]],
    angle_dual: &[f64],
    thermal_tcrp: Option<&[[f64; 3]]>,
    thermal_slacks: Option<&[[f64; 4]]>,
    voltage_tcrp: Option<&[[f64; 3]]>,
    voltage_slacks: Option<&[[f64; 10]]>,
    bus_pq_tcrp: Option<&[[f64; 6]]>,
    bus_pq_slacks: Option<&[[f64; 16]]>,
    hvdc_ends: Option<&[[usize; 2]]>,
    hvdc_params: Option<&[[f64; 12]]>,
    hvdc_sol: Option<&[[f64; 6]]>,
    hvdc_aux: Option<&[[f64; 8]]>,
    tol: f64,
) -> KktAuditReport {
    let n = buses.len();
    let m = lines.len();
    let g = gens.len();
    if n == 0
        || m == 0
        || g == 0
        || ends.len() != m
        || angle_bounds.len() != m
        || load.len() != n
        || bus_sol.len() != n
        || gen_sol.len() != g
        || thermal_sol.len() != m
        || terminal_limits.is_some_and(|rows| rows.len() != m)
        || angle_dual.len() != m
        || !(cost_scale > 0.0 && cost_scale.is_finite())
        || !(tol.is_finite() && tol > 0.0)
        || ends.iter().flatten().any(|&i| i >= n)
        || load.iter().flatten().any(|x| !x.is_finite())
        || !buses.iter().all(valid_bus)
        || gens.iter().any(|&[id, p0, p1, q0, q1, c2, c1, c0]| {
            id < 0.
                || id.fract() != 0.
                || id as usize >= n
                || !valid_interval(p0, p1)
                || !valid_interval(q0, q1)
                || !(c2.is_finite() && c1.is_finite() && c0.is_finite())
        })
        || angle_bounds.iter().any(|&[lo, hi]| !valid_interval(lo, hi))
    {
        return KktAuditReport {
            ok: false,
            kkt: f64::INFINITY,
            ..Default::default()
        };
    }

    for r in bus_sol {
        if !r.iter().all(|v| v.is_finite()) || r[0] <= 0.0 {
            return KktAuditReport {
                ok: false,
                kkt: f64::INFINITY,
                ..Default::default()
            };
        }
    }
    for r in gen_sol {
        if !r.iter().all(|v| v.is_finite()) {
            return KktAuditReport {
                ok: false,
                kkt: f64::INFINITY,
                ..Default::default()
            };
        }
    }
    for r in thermal_sol {
        if !r.iter().all(|v| v.is_finite()) {
            return KktAuditReport {
                ok: false,
                kkt: f64::INFINITY,
                ..Default::default()
            };
        }
    }
    if !angle_dual.iter().all(|v| v.is_finite()) {
        return KktAuditReport {
            ok: false,
            kkt: f64::INFINITY,
            ..Default::default()
        };
    }

    let mut p_bal = vec![0.0_f64; n];
    let mut q_bal = vec![0.0_f64; n];
    let mut dv = vec![0.0_f64; n];
    let mut da = vec![0.0_f64; n];
    let mut tails = vec![[0.0_f64; 4]; n];

    // Loads and bus shunts.
    for i in 0..n {
        let vm = bus_sol[i][0];
        let lp = bus_sol[i][2];
        let lq = bus_sol[i][3];
        let gs = buses[i][0];
        let bs = buses[i][1];
        let v2 = vm * vm;
        let sh_p = gs * v2;
        let sh_q = -bs * v2;
        p_bal[i] = -load[i][0] - sh_p;
        q_bal[i] = -load[i][1] - sh_q;
        dv[i] = -2.0 * (lp * sh_p + lq * sh_q);
    }

    // Generators.
    let mut gen_cost = 0.0_f64;
    let mut max_stat = 0.0_f64;
    let mut max_fb_box = 0.0_f64;
    let mut max_ineq = 0.0_f64;
    let mut max_fixed_err = 0.0_f64;

    for gi in 0..g {
        let bi = gens[gi][0] as usize;
        let [_, pmin, pmax, qmin, qmax, c2, c1, c0] = gens[gi];
        let [pg, qg, mp, mq] = gen_sol[gi];
        accumulate(&mut p_bal[bi], &mut tails[bi][0], pg);
        accumulate(&mut q_bal[bi], &mut tails[bi][1], qg);
        gen_cost += (c2 * pg + c1) * pg + c0;

        let grad_p = (2.0 * c2 * pg + c1) / cost_scale + bus_sol[bi][2];
        let grad_q = bus_sol[bi][3];

        if (pmax - pmin) > 1e-9 {
            max_stat = max_stat.max((grad_p + mp).abs());
            if pmax.is_finite() {
                max_fb_box = max_fb_box.max(fb_scalar(pmax - pg, mp.max(0.0)));
                max_ineq = max_ineq.max(pg - pmax);
            } else {
                max_fb_box = max_fb_box.max(mp.max(0.0));
            }
            if pmin.is_finite() {
                max_fb_box = max_fb_box.max(fb_scalar(pg - pmin, (-mp).max(0.0)));
                max_ineq = max_ineq.max(pmin - pg);
            } else {
                max_fb_box = max_fb_box.max((-mp).max(0.0));
            }
        } else {
            max_fixed_err = max_fixed_err.max((pg - pmin).abs());
        }

        if (qmax - qmin) > 1e-9 {
            max_stat = max_stat.max((grad_q + mq).abs());
            if qmax.is_finite() {
                max_fb_box = max_fb_box.max(fb_scalar(qmax - qg, mq.max(0.0)));
                max_ineq = max_ineq.max(qg - qmax);
            } else {
                max_fb_box = max_fb_box.max(mq.max(0.0));
            }
            if qmin.is_finite() {
                max_fb_box = max_fb_box.max(fb_scalar(qg - qmin, (-mq).max(0.0)));
                max_ineq = max_ineq.max(qmin - qg);
            } else {
                max_fb_box = max_fb_box.max((-mq).max(0.0));
            }
        } else {
            max_fixed_err = max_fixed_err.max((qg - qmin).abs());
        }
    }

    // Branches: flows, gradients, thermal limits, angle limits.
    let mut max_fb_line = 0.0_f64;
    let mut max_fb_angle = 0.0_f64;
    let mut max_angle_viol = 0.0_f64;
    let mut max_dual_neg = 0.0_f64;
    let mut max_th_overload = 0.0_f64;
    let mut thermal_penalty = 0.0_f64;

    for e in 0..m {
        let [f, t] = ends[e];
        let vf = bus_sol[f][0];
        let af = bus_sol[f][1];
        let vt = bus_sol[t][0];
        let at = bus_sol[t][1];
        let diff = af - at;
        let ([pf, qf, pt, qt], rate_sq) = match lines {
            Branches::Admittance(rows) => {
                if !valid_admittance(&rows[e]) {
                    return KktAuditReport {
                        ok: false,
                        kkt: f64::INFINITY,
                        ..Default::default()
                    };
                }
                let [gff, bff, gft, bft, gtt, btt, gtf, btf, limit] = rows[e];
                let (sd, cd) = diff.sin_cos();
                let cm1 = if cd > 0. {
                    -sd * sd / (1. + cd)
                } else {
                    cd - 1.
                };
                (
                    [
                        terminal_component(vf, vt, gff, gft, bft, cm1, sd),
                        terminal_component(vf, vt, -bff, -bft, gft, cm1, sd),
                        terminal_component(vt, vf, gtt, gtf, btf, cm1, -sd),
                        terminal_component(vt, vf, -btt, -btf, gtf, cm1, -sd),
                    ],
                    limit,
                )
            }
            Branches::Pi(rows) => (pi_flows(rows[e], vf, vt, af, at), rows[e][5]),
        };
        if ![pf, qf, pt, qt].iter().all(|z| z.is_finite()) {
            return KktAuditReport {
                ok: false,
                kkt: f64::INFINITY,
                ..Default::default()
            };
        }

        accumulate(&mut p_bal[f], &mut tails[f][0], -pf);
        accumulate(&mut q_bal[f], &mut tails[f][1], -qf);
        accumulate(&mut p_bal[t], &mut tails[t][0], -pt);
        accumulate(&mut q_bal[t], &mut tails[t][1], -qt);

        let mut dual = thermal_sol[e];
        let rated = rate_sq.is_finite();
        if let Some(rows) = terminal_limits {
            let row = rows[e];
            if !crate::opf::valid_terminal_limits(row, rated, ends[e], buses) {
                return KktAuditReport { ok: false, kkt: f64::INFINITY, ..Default::default() };
            }
            for (k, (i, v, p, q)) in [(f, vf, pf, qf), (t, vt, pt, qt)].into_iter().enumerate() {
                let (a, b) = (row[2*k], row[2*k+1]);
                let mu = dual[k];
                if a == 0. && b == 0. {
                    max_fb_line = max_fb_line.max(mu.abs());
                    dual[k] = 0.;
                    continue;
                }
                let current_term = b * v * v;
                let bound = a + current_term;
                let power = p * p + q * q;
                if !(bound.is_finite() && bound > 0. && power.is_finite()) {
                    return KktAuditReport { ok: false, kkt: f64::INFINITY, ..Default::default() };
                }
                // dv is the derivative with respect to log |V| until the final division by |V|.
                accumulate(&mut dv[i], &mut tails[i][2], -2. * mu * current_term);
                let excess = power.sqrt() - bound.sqrt();
                max_fb_line = max_fb_line.max(fb_scalar(bound - power, mu));
                max_dual_neg = max_dual_neg.max(-mu);
                max_ineq = max_ineq.max(excess);
                max_th_overload = max_th_overload.max(excess);
            }
        }
        let [muf, mut_] = dual;
        let (wf_re, wf_im) = if rated {
            (
                -bus_sol[f][2] + 2.0 * muf * pf,
                bus_sol[f][3] - 2.0 * muf * qf,
            )
        } else {
            (-bus_sol[f][2], bus_sol[f][3])
        };
        let (wt_re, wt_im) = if rated {
            (
                -bus_sol[t][2] + 2.0 * mut_ * pt,
                bus_sol[t][3] - 2.0 * mut_ * qt,
            )
        } else {
            (-bus_sol[t][2], bus_sol[t][3])
        };

        // Write A = wf*Sf + wt*St and D = wf*Bf - wt*Bt, with B
        // the diagonal (self) power. Log-voltage derivatives are
        // Re(A +/- D). D uses differences of physical quantities so
        // common prices on a stiff line do not erase its small losses.
        let (dw_re, dw_im) = if rated {
            (
                bus_sol[t][2] - bus_sol[f][2] + 2. * product_difference(muf, pf, mut_, pt),
                bus_sol[f][3] - bus_sol[t][3] - 2. * product_difference(muf, qf, mut_, qt),
            )
        } else {
            (bus_sol[t][2] - bus_sol[f][2], bus_sol[f][3] - bus_sol[t][3])
        };
        let (dr, di) = match lines {
            Branches::Pi(rows) => {
                let [r, x, b, tau, ..] = rows[e];
                let tap = if tau == 0. { 1. } else { tau };
                let dv2 = ((-tap).mul_add(vt, vf) / tap) * (vf / tap + vt);
                let ar = wf_re.mul_add(dv2, dw_re * vt * vt);
                let ai = wf_im.mul_add(dv2, dw_im * vt * vt);
                let (r, x, den) = series_factors(r, x);
                (
                    product_difference(r, ar, x, ai) / den + (0.5 * b) * ai,
                    product_difference(x, ar, -r, ai) / den - (0.5 * b) * ar,
                )
            }
            Branches::Admittance(rows) => {
                let [gff, bff, _, _, gtt, btt, ..] = rows[e];
                let diff2 = (vf - vt) * (vf + vt);
                let br = (gff - gtt).mul_add(vf * vf, gtt * diff2);
                let bi = (btt - bff).mul_add(vf * vf, -btt * diff2);
                (
                    product_difference(wf_re, br, wf_im, bi)
                        + product_difference(dw_re, gtt, -dw_im, btt) * vt * vt,
                    product_difference(wf_re, bi, -wf_im, br)
                        + product_difference(dw_im, gtt, dw_re, btt) * vt * vt,
                )
            }
        };
        let common =
            product_difference(wf_re, pf, wf_im, qf) + product_difference(wt_re, pt, wt_im, qt);
        let rotation =
            product_difference(wt_re, qt, wf_re, qf) + product_difference(wt_im, pt, wf_im, pf);
        for (i, sign) in [(f, 1.), (t, -1.)] {
            accumulate(&mut dv[i], &mut tails[i][2], sign * dr);
            accumulate(&mut dv[i], &mut tails[i][2], common);
            accumulate(&mut da[i], &mut tails[i][3], sign * di);
            accumulate(&mut da[i], &mut tails[i][3], sign * rotation);
            accumulate(&mut da[i], &mut tails[i][3], sign * angle_dual[e]);
        }

        // Angle limits
        let [alo, ahi] = angle_bounds[e];
        let m_lo = diff - alo;
        let m_hi = ahi - diff;
        max_angle_viol = max_angle_viol.max(-m_lo).max(-m_hi);
        max_fb_angle = max_fb_angle
            .max(fb_scalar(m_lo, (-angle_dual[e]).max(0.0)))
            .max(fb_scalar(m_hi, angle_dual[e].max(0.0)));

        // Thermal limits (hard or 2-tier elastic TCRP)
        if rated && terminal_limits.is_none() {
            let sf_sq = pf * pf + qf * qf;
            let st_sq = pt * pt + qt * qt;
            let sf = sf_sq.sqrt();
            let st = st_sq.sqrt();
            let rate = rate_sq.sqrt();
            max_dual_neg = max_dual_neg.max(-muf).max(-mut_);

            let soft_spec = thermal_tcrp.and_then(|arr| arr.get(e).copied());
            let is_soft = soft_spec.map_or(false, |s| s[1].is_finite());
            if is_soft {
                let [w1, c1_s, c2_s] = soft_spec.unwrap();
                let sl = thermal_slacks.and_then(|arr| arr.get(e).copied()).unwrap_or([0.0; 4]);
                let [s1, s2, m1, m2] = sl;
                let r_eff = rate + s1 + s2;
                let r_eff_sq = r_eff * r_eff;
                max_fb_line = max_fb_line
                    .max(fb_scalar(r_eff_sq - sf_sq, muf))
                    .max(fb_scalar(r_eff_sq - st_sq, mut_));
                // 2-tier slack stationarity and complementarity:
                // dL/ds1 = c1_s - 2*(muf + mut_)*r_eff - z_s1_lo + z_s1_hi = 0
                // where z_s1_lo = m1_lo, z_s1_hi = m1_hi (packed as m1 = z_hi - z_lo)
                let dual_pull = 2.0 * (muf + mut_) * r_eff;
                if w1 > 0.0 {
                    max_stat = max_stat.max((c1_s - dual_pull + m1).abs());
                    max_fb_line = max_fb_line
                        .max(fb_scalar(s1, (-m1).max(0.0)))
                        .max(fb_scalar(w1 - s1, m1.max(0.0)));
                }
                max_stat = max_stat.max((c2_s - dual_pull - m2).abs());
                max_dual_neg = max_dual_neg.max(-m2);
                max_fb_line = max_fb_line.max(fb_scalar(s2, m2));
                let ov = (sf.max(st) - rate).max(0.0);
                max_th_overload = max_th_overload.max(ov);
                let u1 = ov.min(w1);
                let u2 = (ov - w1).max(0.0);
                thermal_penalty += cost_scale * (c1_s * u1 + c2_s * u2);
                max_ineq = max_ineq
                    .max(sf - r_eff)
                    .max(st - r_eff)
                    .max(-s1)
                    .max(s1 - w1)
                    .max(-s2);
            } else {
                max_fb_line = max_fb_line
                    .max(fb_scalar(rate_sq - sf_sq, muf))
                    .max(fb_scalar(rate_sq - st_sq, mut_));
                max_ineq = max_ineq.max(sf - rate).max(st - rate);
            }
        }
    }

    // Bus power balance, elastic bus P/Q slacks, HVDC links, voltage/angle stationarity and box complementarity.
    let mut hvdc_cost = 0.0_f64;
    let mut max_fb_hvdc = 0.0_f64;
    if let (Some(dc_ends), Some(dc_params), Some(dc_sol)) = (hvdc_ends, hvdc_params, hvdc_sol) {
        let n_dc = dc_ends.len();
        if dc_params.len() != n_dc || dc_sol.len() != n_dc {
            return KktAuditReport {
                ok: false,
                kkt: f64::INFINITY,
                ..Default::default()
            };
        }
        if let Some(aux) = hvdc_aux {
            if aux.len() != n_dc {
                return KktAuditReport {
                    ok: false,
                    kkt: f64::INFINITY,
                    ..Default::default()
                };
            }
        }
        for d in 0..n_dc {
            let [fr, to] = dc_ends[d];
            if fr >= n || to >= n || fr == to || !dc_sol[d].iter().all(|v| v.is_finite()) {
                return KktAuditReport {
                    ok: false,
                    kkt: f64::INFINITY,
                    ..Default::default()
                };
            }
            let [p_min, p_max, q_fr_min, q_fr_max, q_to_min, q_to_max, loss0, loss1, s_fr_max, s_to_max, c1_s, c2_s] =
                dc_params[d];
            let [p_dc, q_fr, q_to, m_p, m_qfr, m_qto] = dc_sol[d];
            let bidir_lin = loss1 > 0.0 && p_min < 0.0 && p_max > 0.0;
            let s_fr_on = s_fr_max > 0.0 && s_fr_max.is_finite();
            let s_to_on = s_to_max > 0.0 && s_to_max.is_finite();
            let aux = hvdc_aux.map(|a| a[d]).unwrap_or([0.0; 8]);
            if hvdc_aux.is_some() && !aux.iter().all(|v| v.is_finite()) {
                return KktAuditReport {
                    ok: false,
                    kkt: f64::INFINITY,
                    ..Default::default()
                };
            }
            let mu_sfr = if s_fr_on { aux[6] } else { 0.0 };
            let mu_sto = if s_to_on { aux[7] } else { 0.0 };
            let lp_fr = bus_sol[fr][2];
            let lq_fr = bus_sol[fr][3];
            let lp_to = bus_sol[to][2];
            let lq_to = bus_sol[to][3];

            let (p_fr, p_to) = if bidir_lin {
                let eta = 1.0 - loss1;
                let (p_pos, p_neg, m_ppos, m_pneg) = if hvdc_aux.is_some() {
                    (aux[2], aux[3], aux[4], aux[5])
                } else {
                    (p_dc.max(0.0), (-p_dc).max(0.0), m_p, -m_p)
                };
                let pf = 0.5 * loss0 + p_pos - eta * p_neg;
                let pt = 0.5 * loss0 - eta * p_pos + p_neg;
                max_fixed_err = max_fixed_err.max((p_dc - (p_pos - p_neg)).abs());
                hvdc_cost += cost_scale
                    * ((c2_s * p_pos + c1_s) * p_pos + (c2_s * p_neg - c1_s) * p_neg);
                let g_pos = 2.0 * c2_s * p_pos + c1_s - lp_fr + eta * lp_to
                    + 2.0 * mu_sfr * pf
                    - 2.0 * mu_sto * pt * eta;
                let g_neg = 2.0 * c2_s * p_neg - c1_s + eta * lp_fr - lp_to
                    - 2.0 * mu_sfr * pf * eta
                    + 2.0 * mu_sto * pt;
                max_stat = max_stat.max((g_pos + m_ppos).abs()).max((g_neg + m_pneg).abs());
                max_fb_hvdc = max_fb_hvdc
                    .max(fb_scalar(p_max - p_pos, m_ppos.max(0.0)))
                    .max(fb_scalar(p_pos, (-m_ppos).max(0.0)))
                    .max(fb_scalar(-p_min - p_neg, m_pneg.max(0.0)))
                    .max(fb_scalar(p_neg, (-m_pneg).max(0.0)));
                max_ineq = max_ineq
                    .max(p_pos - p_max)
                    .max(-p_pos)
                    .max(p_neg - (-p_min))
                    .max(-p_neg);
                (pf, pt)
            } else {
                let (l0_fr, l0_to, a_fr, a_to) = if loss1 == 0.0 {
                    (0.5 * loss0, 0.5 * loss0, 1.0, 1.0)
                } else if p_min >= 0.0 {
                    (0.0, loss0, 1.0, 1.0 - loss1)
                } else {
                    (loss0, 0.0, 1.0 - loss1, 1.0)
                };
                let pf = l0_fr + a_fr * p_dc;
                let pt = l0_to - a_to * p_dc;
                hvdc_cost += cost_scale * ((c2_s * p_dc + c1_s) * p_dc);
                let g_p = 2.0 * c2_s * p_dc + c1_s - a_fr * lp_fr + a_to * lp_to
                    + 2.0 * mu_sfr * pf * a_fr
                    - 2.0 * mu_sto * pt * a_to;
                if (p_max - p_min) > 1e-9 {
                    max_stat = max_stat.max((g_p + m_p).abs());
                    if p_max.is_finite() {
                        max_fb_hvdc = max_fb_hvdc.max(fb_scalar(p_max - p_dc, m_p.max(0.0)));
                        max_ineq = max_ineq.max(p_dc - p_max);
                    } else {
                        max_fb_hvdc = max_fb_hvdc.max(m_p.max(0.0));
                    }
                    if p_min.is_finite() {
                        max_fb_hvdc = max_fb_hvdc.max(fb_scalar(p_dc - p_min, (-m_p).max(0.0)));
                        max_ineq = max_ineq.max(p_min - p_dc);
                    } else {
                        max_fb_hvdc = max_fb_hvdc.max((-m_p).max(0.0));
                    }
                } else {
                    max_fixed_err = max_fixed_err.max((p_dc - p_min).abs());
                }
                (pf, pt)
            };

            p_bal[fr] -= p_fr;
            p_bal[to] -= p_to;
            q_bal[fr] -= q_fr;
            q_bal[to] -= q_to;

            let g_qfr = -lq_fr + 2.0 * mu_sfr * q_fr;
            if (q_fr_max - q_fr_min) > 1e-9 {
                max_stat = max_stat.max((g_qfr + m_qfr).abs());
                if q_fr_max.is_finite() {
                    max_fb_hvdc = max_fb_hvdc.max(fb_scalar(q_fr_max - q_fr, m_qfr.max(0.0)));
                    max_ineq = max_ineq.max(q_fr - q_fr_max);
                } else {
                    max_fb_hvdc = max_fb_hvdc.max(m_qfr.max(0.0));
                }
                if q_fr_min.is_finite() {
                    max_fb_hvdc = max_fb_hvdc.max(fb_scalar(q_fr - q_fr_min, (-m_qfr).max(0.0)));
                    max_ineq = max_ineq.max(q_fr_min - q_fr);
                } else {
                    max_fb_hvdc = max_fb_hvdc.max((-m_qfr).max(0.0));
                }
            } else {
                max_fixed_err = max_fixed_err.max((q_fr - q_fr_min).abs());
            }

            let g_qto = -lq_to + 2.0 * mu_sto * q_to;
            if (q_to_max - q_to_min) > 1e-9 {
                max_stat = max_stat.max((g_qto + m_qto).abs());
                if q_to_max.is_finite() {
                    max_fb_hvdc = max_fb_hvdc.max(fb_scalar(q_to_max - q_to, m_qto.max(0.0)));
                    max_ineq = max_ineq.max(q_to - q_to_max);
                } else {
                    max_fb_hvdc = max_fb_hvdc.max(m_qto.max(0.0));
                }
                if q_to_min.is_finite() {
                    max_fb_hvdc = max_fb_hvdc.max(fb_scalar(q_to - q_to_min, (-m_qto).max(0.0)));
                    max_ineq = max_ineq.max(q_to_min - q_to);
                } else {
                    max_fb_hvdc = max_fb_hvdc.max((-m_qto).max(0.0));
                }
            } else {
                max_fixed_err = max_fixed_err.max((q_to - q_to_min).abs());
            }

            if s_fr_on {
                let s_sq = p_fr * p_fr + q_fr * q_fr;
                let lim_sq = s_fr_max * s_fr_max;
                max_dual_neg = max_dual_neg.max(-mu_sfr);
                max_fb_hvdc = max_fb_hvdc.max(fb_scalar(lim_sq - s_sq, mu_sfr));
                max_ineq = max_ineq.max(s_sq.sqrt() - s_fr_max);
            }
            if s_to_on {
                let s_sq = p_to * p_to + q_to * q_to;
                let lim_sq = s_to_max * s_to_max;
                max_dual_neg = max_dual_neg.max(-mu_sto);
                max_fb_hvdc = max_fb_hvdc.max(fb_scalar(lim_sq - s_sq, mu_sto));
                max_ineq = max_ineq.max(s_sq.sqrt() - s_to_max);
            }
        }
    }

    let mut max_pf = 0.0_f64;
    let mut max_v_viol = 0.0_f64;
    let mut voltage_penalty = 0.0_f64;
    let mut bus_p_penalty = 0.0_f64;
    let mut bus_q_penalty = 0.0_f64;
    let mut max_bus_p_mis = 0.0_f64;
    let mut max_bus_q_mis = 0.0_f64;

    for i in 0..n {
        let [vm, va, lp, lq, mv, ma] = bus_sol[i];
        let [_, _, vmin, vmax, amin, amax] = buses[i];

        let mut p_res = p_bal[i] + tails[i][0];
        let mut q_res = q_bal[i] + tails[i][1];
        dv[i] += tails[i][2];
        da[i] += tails[i][3];
        if ![p_res, q_res, dv[i], da[i]].iter().all(|v| v.is_finite()) {
            return KktAuditReport {
                ok: false,
                kkt: f64::INFINITY,
                ..Default::default()
            };
        }
        max_bus_p_mis = max_bus_p_mis.max(p_res.abs());
        max_bus_q_mis = max_bus_q_mis.max(q_res.abs());

        if let Some(pq_cfg_all) = bus_pq_tcrp {
            if let Some(&cfg) = pq_cfg_all.get(i) {
                let sl_row = bus_pq_slacks
                    .and_then(|arr| arr.get(i).copied())
                    .unwrap_or([0.0; 16]);
                if !sl_row.iter().all(|v| v.is_finite()) {
                    return KktAuditReport {
                        ok: false,
                        kkt: f64::INFINITY,
                        ..Default::default()
                    };
                }
                for ch in 0..2 {
                    let w1 = cfg[3 * ch];
                    let c1_s = cfg[3 * ch + 1];
                    let c2_s = cfg[3 * ch + 2];
                    if !c1_s.is_finite() {
                        continue;
                    }
                    let base = 8 * ch;
                    let sp1 = sl_row[base];
                    let sp2 = sl_row[base + 1];
                    let sn1 = sl_row[base + 2];
                    let sn2 = sl_row[base + 3];
                    let mp1 = sl_row[base + 4];
                    let mp2 = sl_row[base + 5];
                    let mn1 = sl_row[base + 6];
                    let mn2 = sl_row[base + 7];
                    let lam = if ch == 0 { lp } else { lq };
                    let phys_mis = if ch == 0 { p_res.abs() } else { q_res.abs() };
                    let s_net = (sp1 + sp2) - (sn1 + sn2);
                    if ch == 0 {
                        p_res += s_net;
                    } else {
                        q_res += s_net;
                    }
                    if w1 > 0.0 {
                        max_stat = max_stat
                            .max((c1_s + lam + mp1).abs())
                            .max((c1_s - lam + mn1).abs());
                        max_fb_box = max_fb_box
                            .max(fb_scalar(sp1, (-mp1).max(0.0)))
                            .max(fb_scalar(w1 - sp1, mp1.max(0.0)))
                            .max(fb_scalar(sn1, (-mn1).max(0.0)))
                            .max(fb_scalar(w1 - sn1, mn1.max(0.0)));
                        max_ineq = max_ineq
                            .max(-sp1)
                            .max(sp1 - w1)
                            .max(-sn1)
                            .max(sn1 - w1);
                    }
                    max_stat = max_stat
                        .max((c2_s + lam - mp2).abs())
                        .max((c2_s - lam - mn2).abs());
                    max_dual_neg = max_dual_neg.max(-mp2).max(-mn2);
                    max_fb_box = max_fb_box
                        .max(fb_scalar(sp2, mp2))
                        .max(fb_scalar(sn2, mn2));
                    max_ineq = max_ineq.max(-sp2).max(-sn2);
                    let u1 = phys_mis.min(w1);
                    let u2 = (phys_mis - w1).max(0.0);
                    let pen = cost_scale * (c1_s * u1 + c2_s * u2);
                    if ch == 0 {
                        bus_p_penalty += pen;
                    } else {
                        bus_q_penalty += pen;
                    }
                }
            }
        }

        max_pf = max_pf.max(p_res.abs()).max(q_res.abs());

        let v_spec = voltage_tcrp.and_then(|arr| arr.get(i).copied());
        let v_soft = v_spec.map_or(false, |s| s[1].is_finite());

        let (vlo_eff, vhi_eff) = if v_soft {
            let [w1, c1_s, c2_s] = v_spec.unwrap();
            let vs = voltage_slacks.and_then(|arr| arr.get(i).copied()).unwrap_or([0.0; 10]);
            let [sl1, sl2, su1, su2, zl, zu, ml1, ml2, mu1, mu2] = vs;
            let sig_l = sl1 + sl2;
            let sig_u = su1 + su2;
            // Stationarity of voltage slacks:
            // tier 1 (two-sided 0 <= s1 <= w1): c1 - z + m1 = 0
            // tier 2 (one-sided s2 >= 0, m2 >= 0): c2 - z - m2 = 0
            if w1 > 0.0 {
                max_stat = max_stat
                    .max((c1_s - zl + ml1).abs())
                    .max((c1_s - zu + mu1).abs());
                max_fb_box = max_fb_box
                    .max(fb_scalar(sl1, (-ml1).max(0.0)))
                    .max(fb_scalar(w1 - sl1, ml1.max(0.0)))
                    .max(fb_scalar(su1, (-mu1).max(0.0)))
                    .max(fb_scalar(w1 - su1, mu1.max(0.0)));
            }
            max_stat = max_stat
                .max((c2_s - zl - ml2).abs())
                .max((c2_s - zu - mu2).abs());
            max_dual_neg = max_dual_neg.max(-zl).max(-zu).max(-ml2).max(-mu2);
            max_fb_box = max_fb_box
                .max(fb_scalar(sl2, ml2))
                .max(fb_scalar(su2, mu2))
                .max(((zu - zl) - mv).abs());
            let vv = (vmin - vm).max(vm - vmax).max(0.0);
            max_v_viol = max_v_viol.max(vv);
            let u1 = vv.min(w1);
            let u2 = (vv - w1).max(0.0);
            voltage_penalty += cost_scale * (c1_s * u1 + c2_s * u2);
            (vmin - sig_l, vmax + sig_u)
        } else {
            (vmin, vmax)
        };

        let grad_v = dv[i] / vm;
        if (vhi_eff - vlo_eff) > 1e-9 {
            max_stat = max_stat.max((grad_v + mv).abs());
            max_fb_box = max_fb_box
                .max(fb_scalar(vhi_eff - vm, mv.max(0.0)))
                .max(fb_scalar(vm - vlo_eff, (-mv).max(0.0)));
            max_ineq = max_ineq.max(vm - vhi_eff).max(vlo_eff - vm);
        } else {
            max_fixed_err = max_fixed_err.max((vm - vlo_eff).abs());
        }

        if (amax - amin) > 1e-9 {
            max_stat = max_stat.max((da[i] + ma).abs());
            if amax.is_finite() {
                max_fb_box = max_fb_box.max(fb_scalar(amax - va, ma.max(0.0)));
                max_ineq = max_ineq.max(va - amax);
            } else {
                max_fb_box = max_fb_box.max(ma.max(0.0));
            }
            if amin.is_finite() {
                max_fb_box = max_fb_box.max(fb_scalar(va - amin, (-ma).max(0.0)));
                max_ineq = max_ineq.max(amin - va);
            } else {
                max_fb_box = max_fb_box.max((-ma).max(0.0));
            }
        } else {
            max_pf = max_pf.max((va - amin).abs());
            max_fixed_err = max_fixed_err.max((va - amin).abs());
        }
    }

    let kkt = max_stat
        .max(max_pf)
        .max(max_fb_box)
        .max(max_fb_line)
        .max(max_fb_angle)
        .max(max_fb_hvdc)
        .max(max_fixed_err)
        .max(max_dual_neg);
    let ineq = max_ineq.max(max_angle_viol);
    let total_cost = gen_cost + hvdc_cost + thermal_penalty + voltage_penalty + bus_p_penalty + bus_q_penalty;
    let ok = kkt.is_finite()
        && ineq.is_finite()
        && total_cost.is_finite()
        && max_angle_viol <= 1e-9
        && kkt.max(ineq) < tol;

    KktAuditReport {
        ok,
        cost: gen_cost,
        thermal_penalty,
        voltage_penalty,
        bus_p_penalty,
        bus_q_penalty,
        hvdc_cost,
        total_cost,
        kkt,
        pf: max_pf,
        stationarity: max_stat,
        fb_box: max_fb_box,
        fb_line: max_fb_line,
        fb_angle: max_fb_angle,
        fb_hvdc: max_fb_hvdc,
        ineq,
        angle_violation: max_angle_viol,
        dual_negative: max_dual_neg,
        max_thermal_overload_pu: max_th_overload,
        max_voltage_violation_pu: max_v_viol,
        max_bus_p_mismatch_pu: max_bus_p_mis,
        max_bus_q_mismatch_pu: max_bus_q_mis,
    }
}
