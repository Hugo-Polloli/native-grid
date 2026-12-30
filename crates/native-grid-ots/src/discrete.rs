//! Pure-Rust discrete control helpers for OLTC taps, PST phase shifters, and switched shunts.
//!
//! Includes exact O(|V| + |E|) KKT Envelope Theorem sensitivities `(dJ*/dtap, dJ*/dphi, dJ*/db_sh, dJ*/dg_sh)`,
//! 2x2 branch admittance recomputation (standard symmetric and ARPA-E C3 asymmetric pi models),
//! and discrete lattice projection/snapping.

use native_grid_core::types::BranchAdmittance;

/// Standard OLTC tap lattice: 0.90 to 1.10 in steps of 0.00625 pu (33 taps).
pub const OLTC_TAP_MIN: f64 = 0.90;
pub const OLTC_TAP_MAX: f64 = 1.10;
pub const OLTC_TAP_STEP: f64 = 0.00625;

/// Standard PST shift lattice: -30 deg to +30 deg in steps of 2 deg (31 steps).
pub const PST_SHIFT_MIN_DEG: f64 = -30.0;
pub const PST_SHIFT_MAX_DEG: f64 = 30.0;
pub const PST_SHIFT_STEP_DEG: f64 = 2.0;

/// Exact first-order KKT Envelope Theorem sensitivities for discrete network controls.
#[derive(Clone, Debug)]
pub struct DiscreteSensitivities {
    /// `dJ* / d(tap_e)` in `$/pu` (length `m`).
    pub dj_dtap: Vec<f64>,
    /// `dJ* / d(phi_e)` in `$/rad` (length `m`).
    pub dj_dphi: Vec<f64>,
    /// `dJ* / d(bs_i)` in `$/pu` (length `n`).
    pub dj_dbs: Vec<f64>,
}

/// Extended exact first-order KKT Envelope Theorem sensitivities for discrete network controls,
/// adding bus switched-shunt conductance sensitivity `dJ*/dg_s` for the ARPA-E C3 shunt model.
#[derive(Clone, Debug)]
pub struct DiscreteSensitivitiesEx {
    /// `dJ* / d(tap_e)` in `$/pu` (length `m`).
    pub dj_dtap: Vec<f64>,
    /// `dJ* / d(phi_e)` in `$/rad` (length `m`).
    pub dj_dphi: Vec<f64>,
    /// `dJ* / d(bs_i)` in `$/pu` (length `n`).
    pub dj_dbs: Vec<f64>,
    /// `dJ* / d(gs_i)` in `$/pu` (length `n`): `-cost_scale * lp[i] * vm[i]^2`.
    pub dj_dgs: Vec<f64>,
}

/// Compute exact bus shunt sensitivities `(dJ*/dbs, dJ*/dgs)` for a single bus row.
#[inline]
pub(crate) fn bus_shunt_sensitivities(bus_row: [f64; 6], cost_scale: f64) -> (f64, f64) {
    let vm = bus_row[0];
    let lp = bus_row[2];
    let lq = bus_row[3];
    (cost_scale * lq * vm * vm, -cost_scale * lp * vm * vm)
}

/// Compute exact branch `(dJ*/dtap, dJ*/dphi)` KKT Envelope Theorem sensitivities for one branch.
#[inline]
pub(crate) fn branch_tap_phi_sensitivity(
    end: [usize; 2],
    line: [f64; 9],
    tap_ratio: f64,
    bus_sol: &[[f64; 6]],
    thermal_mu: [f64; 2],
    cost_scale: f64,
) -> (f64, f64) {
    let [f, t] = end;
    let [gff, bff, gft, bft, gtt, btt, gtf, btf, rate_sq] = line;
    let vf = bus_sol[f][0];
    let af = bus_sol[f][1];
    let lpf = bus_sol[f][2];
    let lqf = bus_sol[f][3];
    let vt = bus_sol[t][0];
    let at = bus_sol[t][1];
    let lpt = bus_sol[t][2];
    let lqt = bus_sol[t][3];

    let dva = af - at;
    let (sd, cd) = dva.sin_cos();
    let vft = vf * vt;

    // bf = (Gff - j Bff) * vf^2
    let bf_re = gff * vf * vf;
    let bf_im = -bff * vf * vf;
    // cf = (Gft - j Bft) * vf * vt * (cd + j sd)
    let cf_re = vft * (gft * cd + bft * sd);
    let cf_im = vft * (gft * sd - bft * cd);
    let pf = bf_re + cf_re;
    let qf = bf_im + cf_im;

    // bt = (Gtt - j Btt) * vt^2
    let bt_re = gtt * vt * vt;
    let bt_im = -btt * vt * vt;
    // ct = (Gtf - j Btf) * vt * vf * (cd - j sd)
    let ct_re = vft * (gtf * cd - btf * sd);
    let ct_im = vft * (-gtf * sd - btf * cd);
    let pt = bt_re + ct_re;
    let qt = bt_im + ct_im;

    let (wf_re, wf_im, wt_re, wt_im) = if rate_sq.is_finite() {
        let [muf, mut_] = thermal_mu;
        (
            -lpf + 2.0 * muf * pf,
            lqf - 2.0 * muf * qf,
            -lpt + 2.0 * mut_ * pt,
            lqt - 2.0 * mut_ * qt,
        )
    } else {
        (-lpf, lqf, -lpt, lqt)
    };

    // Re(wf * (2*bf + cf) + wt * ct)
    let term_f_re = wf_re * (2.0 * bf_re + cf_re) - wf_im * (2.0 * bf_im + cf_im);
    let term_t_re = wt_re * ct_re - wt_im * ct_im;
    let tap = if tap_ratio > 0.0 { tap_ratio } else { 1.0 };
    let dj_dtap = -(cost_scale / tap) * (term_f_re + term_t_re);

    // Im(wf * cf - wt * ct)
    let im_wf_cf = wf_re * cf_im + wf_im * cf_re;
    let im_wt_ct = wt_re * ct_im + wt_im * ct_re;
    let dj_dphi = cost_scale * (im_wf_cf - im_wt_ct);

    (dj_dtap, dj_dphi)
}

/// Compute exact O(|V| + |E|) KKT Envelope Theorem sensitivities `(dJ*/dtap, dJ*/dphi, dJ*/db_sh)`.
///
/// Inputs are in ORIGINAL (unranked) bus/branch indexing:
/// - `ends`: `[m][2]`
/// - `lines`: `[m][9]` `[Gff, Bff, Gft, Bft, Gtt, Btt, Gtf, Btf, rate_sq]`
/// - `tap_ratio`: `[m]` (`> 0`)
/// - `bus_sol`: `[n][6]` `[vm, va, lp, lq, mv, ma]`
/// - `thermal_sol`: `[m][2]` `[mu_sf, mu_st]`
/// - `cost_scale`: positive scalar
pub fn compute_discrete_sensitivities(
    ends: &[[usize; 2]],
    lines: &[[f64; 9]],
    tap_ratio: &[f64],
    bus_sol: &[[f64; 6]],
    thermal_sol: &[[f64; 2]],
    cost_scale: f64,
) -> DiscreteSensitivities {
    let n = bus_sol.len();
    let m = ends.len();
    let mut dj_dtap = vec![0.0; m];
    let mut dj_dphi = vec![0.0; m];
    let mut dj_dbs = vec![0.0; n];

    for i in 0..n {
        let (dbs, _) = bus_shunt_sensitivities(bus_sol[i], cost_scale);
        dj_dbs[i] = dbs;
    }

    for e in 0..m {
        let (dt, dp) = branch_tap_phi_sensitivity(
            ends[e],
            lines[e],
            tap_ratio[e],
            bus_sol,
            thermal_sol[e],
            cost_scale,
        );
        dj_dtap[e] = dt;
        dj_dphi[e] = dp;
    }

    DiscreteSensitivities {
        dj_dtap,
        dj_dphi,
        dj_dbs,
    }
}

/// Compute exact O(|V| + |E|) KKT Envelope Theorem sensitivities
/// `(dJ*/dtap, dJ*/dphi, dJ*/db_sh, dJ*/dg_sh)`.
///
/// Extends [`compute_discrete_sensitivities`] with bus switched-shunt conductance sensitivity
/// `dJ*/dg_s[b] = -cost_scale * lp[b] * vm[b]^2` matching the ARPA-E C3 switched-shunt model.
/// All inputs are in ORIGINAL (unranked) bus/branch indexing.
pub fn compute_discrete_sensitivities_ex(
    ends: &[[usize; 2]],
    lines: &[[f64; 9]],
    tap_ratio: &[f64],
    bus_sol: &[[f64; 6]],
    thermal_sol: &[[f64; 2]],
    cost_scale: f64,
) -> DiscreteSensitivitiesEx {
    let base = compute_discrete_sensitivities(
        ends,
        lines,
        tap_ratio,
        bus_sol,
        thermal_sol,
        cost_scale,
    );
    let mut dj_dgs = Vec::with_capacity(bus_sol.len());
    for row in bus_sol {
        let vm = row[0];
        let lp = row[2];
        dj_dgs.push(-cost_scale * lp * vm * vm);
    }
    DiscreteSensitivitiesEx {
        dj_dtap: base.dj_dtap,
        dj_dphi: base.dj_dphi,
        dj_dbs: base.dj_dbs,
        dj_dgs,
    }
}

/// Recompute a branch's `[Gff, Bff, Gft, Bft, Gtt, Btt, Gtf, Btf, rate_sq]` row
/// after updating OLTC tap ratio or PST phase shift angle.
#[inline]
pub fn recompute_branch_row(
    r: f64,
    x: f64,
    b_chg: f64,
    tap: f64,
    shift_rad: f64,
    rate_sq: f64,
) -> [f64; 9] {
    BranchAdmittance::from_pi_model(r, x, b_chg, tap, shift_rad).to_line_row(rate_sq)
}

/// Recompute a branch/transformer `[Gff, Bff, Gft, Bft, Gtt, Btt, Gtf, Btf, rate_sq]` row
/// using the ARPA-E C3 asymmetric pi model (`c3_spec.py:2284-2373`).
///
/// Matches the exact C3 active/reactive branch flow equations:
/// - `p_fr = (g_sr + g_fr) * (vf/tap)^2 - (vf*vt/tap) * (g_sr*cos(dth) + b_sr*sin(dth))`
/// - `q_fr = -(b_sr + b_fr + 0.5*b_ch) * (vf/tap)^2 + (vf*vt/tap) * (b_sr*cos(dth) - g_sr*sin(dth))`
/// - `p_to = (g_sr + g_to) * vt^2 - (vf*vt/tap) * (g_sr*cos(dth) - b_sr*sin(dth))`
/// - `q_to = -(b_sr + b_to + 0.5*b_ch) * vt^2 + (vf*vt/tap) * (b_sr*cos(dth) + g_sr*sin(dth))`
///
/// where `dth = theta_f - theta_t - shift_rad`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn recompute_admittance_c3(
    g_sr: f64,
    b_sr: f64,
    b_ch: f64,
    g_fr: f64,
    b_fr: f64,
    g_to: f64,
    b_to: f64,
    tap: f64,
    shift_rad: f64,
    rate_sq: f64,
) -> [f64; 9] {
    let tap_eff = if tap > 0.0 { tap } else { 1.0 };
    let inv_tap = 1.0 / tap_eff;
    let inv_tap2 = inv_tap * inv_tap;
    let (sin_s, cos_s) = shift_rad.sin_cos();

    let gff = (g_sr + g_fr) * inv_tap2;
    let bff = (b_sr + b_fr + 0.5 * b_ch) * inv_tap2;
    let gft = -(g_sr * cos_s - b_sr * sin_s) * inv_tap;
    let bft = -(g_sr * sin_s + b_sr * cos_s) * inv_tap;
    let gtt = g_sr + g_to;
    let btt = b_sr + b_to + 0.5 * b_ch;
    let gtf = -(g_sr * cos_s + b_sr * sin_s) * inv_tap;
    let btf = -(-g_sr * sin_s + b_sr * cos_s) * inv_tap;

    [gff, bff, gft, bft, gtt, btt, gtf, btf, rate_sq]
}

/// Snap continuous tap ratio onto a uniform discrete OLTC lattice `[min_tap, max_tap]` with `step`.
#[inline]
pub fn snap_oltc_tap(tap: f64, min_tap: f64, max_tap: f64, step: f64) -> f64 {
    let clamped = tap.clamp(min_tap, max_tap);
    if !(step > 0.0) {
        return clamped;
    }
    let k = ((clamped - min_tap) / step).round();
    (min_tap + k * step).clamp(min_tap, max_tap)
}

/// Snap continuous phase shift (rad) onto a uniform discrete PST lattice `[min_rad, max_rad]` with `step_rad`.
#[inline]
pub fn snap_pst_shift(shift_rad: f64, min_rad: f64, max_rad: f64, step_rad: f64) -> f64 {
    let clamped = shift_rad.clamp(min_rad, max_rad);
    if !(step_rad > 0.0) {
        return clamped;
    }
    let k = ((clamped - min_rad) / step_rad).round();
    (min_rad + k * step_rad).clamp(min_rad, max_rad)
}

/// Snap continuous switched-shunt susceptance `bs` onto `k * b_step` with `k in 0..=max_steps`.
#[inline]
pub fn snap_switched_shunt(bs: f64, b_step: f64, max_steps: u32) -> (u32, f64) {
    if b_step.abs() < 1e-15 || max_steps == 0 {
        return (0, 0.0);
    }
    let raw_k = (bs / b_step).round();
    let k = raw_k.clamp(0.0, max_steps as f64) as u32;
    (k, (k as f64) * b_step)
}
