//! Pure-Rust O(|E|) exact AC KKT dual switching sensitivity scorer and candidate ranker.

use native_grid_core::topology::{find_bridges, new_bridges_created};

/// Per-branch exact first-order Lagrangian switching sensitivity `dL / dz_e` at `z_e = 1` ($/h).
///
/// Positive `g_*` means opening branch `e` (`dz_e = -1`) reduces cost at first-order rate `g_*`,
/// i.e. predicted `delta_cost = -g_* < 0`.
#[derive(Clone, Debug)]
pub struct FirstOrderSensitivity {
    pub g_p: Vec<f64>,
    pub g_q: Vec<f64>,
    pub g_pq: Vec<f64>,
    pub g_therm: Vec<f64>,
    pub g_ang: Vec<f64>,
    pub g_adm: Vec<f64>,
    pub g_full: Vec<f64>,
    pub pf: Vec<f64>,
    pub qf: Vec<f64>,
    pub pt: Vec<f64>,
    pub qt: Vec<f64>,
    pub sf_sq: Vec<f64>,
    pub st_sq: Vec<f64>,
    pub dva: Vec<f64>,
}

/// Ranked candidate branch for opening under Optimal Transmission Switching (OTS / SC-OTS).
#[derive(Copy, Clone, Debug)]
pub struct SwitchCandidate {
    pub branch: usize,
    pub g_pq: f64,
    pub g_adm: f64,
    pub g_full: f64,
    pub predicted_delta_cost: f64,
    pub is_bridge: bool,
    pub creates_new_bridge: bool,
}

/// Compute exact O(|E|) first-order AC KKT dual switching sensitivity for every branch.
///
/// Inputs are in ORIGINAL (unranked) bus/branch indexing:
/// - `ends`: `[m][2]` `[f_bus, t_bus]`
/// - `lines`: `[m][9]` `[Gff, Bff, Gft, Bft, Gtt, Btt, Gtf, Btf, rate_sq]`
/// - `bus_sol`: `[n][6]` `[vm, va, lp, lq, mv, ma]`
/// - `thermal_sol`: `[m][2]` `[mu_sf, mu_st]`
/// - `angle_dual`: `[m]`
/// - `cost_scale`: positive scalar scaling factor used by the AC-OPF solver
pub fn compute_first_order_sensitivity(
    ends: &[[usize; 2]],
    lines: &[[f64; 9]],
    bus_sol: &[[f64; 6]],
    thermal_sol: &[[f64; 2]],
    angle_dual: &[f64],
    cost_scale: f64,
) -> FirstOrderSensitivity {
    let m = ends.len();
    let mut g_p = vec![0.0; m];
    let mut g_q = vec![0.0; m];
    let mut g_pq = vec![0.0; m];
    let mut g_therm = vec![0.0; m];
    let mut g_ang = vec![0.0; m];
    let mut g_adm = vec![0.0; m];
    let mut g_full = vec![0.0; m];
    let mut pf_v = vec![0.0; m];
    let mut qf_v = vec![0.0; m];
    let mut pt_v = vec![0.0; m];
    let mut qt_v = vec![0.0; m];
    let mut sf_sq_v = vec![0.0; m];
    let mut st_sq_v = vec![0.0; m];
    let mut dva_v = vec![0.0; m];

    for e in 0..m {
        let [f, t] = ends[e];
        let [gff, bff, gft, bft, gtt, btt, gtf, btf, rate_sq] = lines[e];
        let vf = bus_sol[f][0];
        let af = bus_sol[f][1];
        let lpf = bus_sol[f][2];
        let lqf = bus_sol[f][3];
        let vt = bus_sol[t][0];
        let at = bus_sol[t][1];
        let lpt = bus_sol[t][2];
        let lqt = bus_sol[t][3];

        let dva = af - at;
        let (sin_d, cos_d) = dva.sin_cos();
        let vf2 = vf * vf;
        let vt2 = vt * vt;
        let vft = vf * vt;

        let pf = gff * vf2 + vft * (gft * cos_d + bft * sin_d);
        let qf = -bff * vf2 + vft * (gft * sin_d - bft * cos_d);
        let pt = gtt * vt2 + vft * (gtf * cos_d - btf * sin_d);
        let qt = -btt * vt2 + vft * (-gtf * sin_d - btf * cos_d);

        let sf_sq = pf * pf + qf * qf;
        let st_sq = pt * pt + qt * qt;
        let (muf, mut_) = if rate_sq.is_finite() {
            (thermal_sol[e][0], thermal_sol[e][1])
        } else {
            (0.0, 0.0)
        };

        let gp = cost_scale * (-lpf * pf - lpt * pt);
        let gq = cost_scale * (-lqf * qf - lqt * qt);
        let gpq = gp + gq;
        let gth = (2.0 * cost_scale) * (muf * sf_sq + mut_ * st_sq);
        let gan = cost_scale * angle_dual[e] * dva;
        let gadm = gpq + gth;
        let gfl = gadm + gan;

        g_p[e] = gp;
        g_q[e] = gq;
        g_pq[e] = gpq;
        g_therm[e] = gth;
        g_ang[e] = gan;
        g_adm[e] = gadm;
        g_full[e] = gfl;
        pf_v[e] = pf;
        qf_v[e] = qf;
        pt_v[e] = pt;
        qt_v[e] = qt;
        sf_sq_v[e] = sf_sq;
        st_sq_v[e] = st_sq;
        dva_v[e] = dva;
    }

    FirstOrderSensitivity {
        g_p,
        g_q,
        g_pq,
        g_therm,
        g_ang,
        g_adm,
        g_full,
        pf: pf_v,
        qf: qf_v,
        pt: pt_v,
        qt: qt_v,
        sf_sq: sf_sq_v,
        st_sq: st_sq_v,
        dva: dva_v,
    }
}

/// Filter Tarjan bridges (and optionally edges that create new bridges for N-1 2-edge security)
/// and rank non-bridge switch candidates by most-negative predicted cost delta (`-g_pq`).
///
/// When `enforce_two_edge_preservation` is enabled and `top_k > 0`, candidates are sorted first
/// and evaluated lazily so utility-scale 20k-bus grids only run O(`top_k * (|V| + |E|)`) Tarjan
/// checks instead of O(`|E| * (|V| + |E|)`).
pub fn rank_switch_candidates(
    n: usize,
    ends: &[[usize; 2]],
    sens: &FirstOrderSensitivity,
    enforce_two_edge_preservation: bool,
    top_k: usize,
) -> Vec<SwitchCandidate> {
    let m = ends.len();
    let bridges = find_bridges(n, ends, None);
    let mut non_bridge = Vec::with_capacity(m);
    for e in 0..m {
        if !bridges[e] {
            non_bridge.push(e);
        }
    }
    non_bridge.sort_by(|&a, &b| {
        (-sens.g_pq[a])
            .partial_cmp(&(-sens.g_pq[b]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let cap = if top_k > 0 {
        top_k.min(non_bridge.len())
    } else {
        non_bridge.len()
    };
    let mut cands = Vec::with_capacity(cap);
    for e in non_bridge {
        if enforce_two_edge_preservation && !new_bridges_created(n, ends, &bridges, &[e]).is_empty()
        {
            continue;
        }
        cands.push(SwitchCandidate {
            branch: e,
            g_pq: sens.g_pq[e],
            g_adm: sens.g_adm[e],
            g_full: sens.g_full[e],
            predicted_delta_cost: -sens.g_pq[e],
            is_bridge: false,
            creates_new_bridge: false,
        });
        if top_k > 0 && cands.len() >= top_k {
            break;
        }
    }
    cands
}
