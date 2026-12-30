//! N-1 Security-Constrained Optimal Transmission Switching (SC-OTS) topology and certification.

use native_grid_core::topology::{connected_components_masked, find_bridges, new_bridges_created};
use native_grid_scopf::{
    batch_create, batch_destroy, batch_exec_create, batch_exec_destroy, batch_order,
    batch_solve_base, batch_solve_n1, BatchMode,
};

/// Result of full N-1 AC certification for a candidate switched topology via `native-grid-scopf`.
#[derive(Clone, Debug)]
pub struct ScOtsN1Certification {
    pub topology_ok: bool,
    pub base_converged: bool,
    pub n_contingencies: usize,
    pub n_converged: usize,
    pub max_kkt: f64,
}

/// Certify a candidate topology (with `open_edges` removed) against all non-bridging N-1 AC
/// contingencies using `native-grid-scopf`'s zero-rebuild Batched SIMD N-1 engine.
#[allow(clippy::too_many_arguments)]
pub fn certify_scots_n1(
    ends: &[[usize; 2]],
    buses: &[[f64; 6]],
    lines: &[[f64; 9]],
    angle_bounds: &[[f64; 2]],
    gens: &[[f64; 7]],
    load: &[[f64; 2]],
    log_tap: &[f64],
    shift_rad: &[f64],
    slack_bus: usize,
    open_edges: &[usize],
    n_threads: usize,
    mode: BatchMode,
) -> ScOtsN1Certification {
    let n = buses.len();
    let m_all = ends.len();
    let ng = gens.len();
    let topo = check_scots_topology(n, ends, open_edges);
    if !topo.connected {
        return ScOtsN1Certification {
            topology_ok: false,
            base_converged: false,
            n_contingencies: 0,
            n_converged: 0,
            max_kkt: f64::INFINITY,
        };
    }

    let mut is_open = vec![false; m_all];
    for &e in open_edges {
        if e < m_all {
            is_open[e] = true;
        }
    }
    let mut sub_ends = Vec::with_capacity(m_all);
    let mut sub_lines = Vec::with_capacity(m_all);
    let mut sub_bounds = Vec::with_capacity(m_all);
    let mut sub_lt = Vec::with_capacity(m_all);
    let mut sub_sh = Vec::with_capacity(m_all);
    for e in 0..m_all {
        if !is_open[e] {
            sub_ends.push(ends[e]);
            sub_lines.push(lines[e]);
            sub_bounds.push(angle_bounds[e]);
            sub_lt.push(log_tap[e]);
            sub_sh.push(shift_rad[e]);
        }
    }
    let m = sub_ends.len();
    let cuts = list_non_bridge_contingencies(n, &sub_ends, None);
    let k_cont = cuts.len();

    let mut rank = vec![0usize; n];
    unsafe { batch_order(n, m, sub_ends.as_ptr(), rank.as_mut_ptr()) };
    let mut order = vec![0usize; n];
    for (o, &r) in rank.iter().enumerate() {
        order[r] = o;
    }
    let ends_r: Vec<[usize; 2]> = sub_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
    let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| buses[o]).collect();
    let load_r: Vec<[f64; 2]> = order.iter().map(|&o| load[o]).collect();
    let gens_r: Vec<[f64; 7]> = gens
        .iter()
        .map(|r| {
            let mut g = *r;
            g[0] = rank[r[0] as usize] as f64;
            g
        })
        .collect();
    let shifted = sub_sh.iter().any(|&s| s.abs() > 0.1) as u8;
    let model = unsafe {
        batch_create(
            n,
            m,
            ng,
            ends_r.as_ptr(),
            buses_r.as_ptr(),
            sub_lines.as_ptr(),
            gens_r.as_ptr(),
            sub_bounds.as_ptr(),
            sub_lt.as_ptr(),
            sub_sh.as_ptr(),
            rank[slack_bus],
            shifted,
        )
    };
    if model.is_null() {
        return ScOtsN1Certification {
            topology_ok: topo.two_edge_preserved,
            base_converged: false,
            n_contingencies: k_cont,
            n_converged: 0,
            max_kkt: f64::INFINITY,
        };
    }
    let exec = unsafe { batch_exec_create(model, n_threads.max(1), 1, 1) };
    if exec.is_null() {
        unsafe { batch_destroy(model) };
        return ScOtsN1Certification {
            topology_ok: topo.two_edge_preserved,
            base_converged: false,
            n_contingencies: k_cont,
            n_converged: 0,
            max_kkt: f64::INFINITY,
        };
    }

    let mut base_bus = vec![[0.0; 6]; n];
    let mut base_gen = vec![[0.0; 4]; ng];
    let mut base_th = vec![[0.0; 2]; m];
    let mut base_ang = vec![0.0; m];
    let mut base_it = 0i32;
    let mut base_kkt = f64::INFINITY;
    let base_ok = unsafe {
        batch_solve_base(
            model,
            exec,
            load_r.as_ptr(),
            base_bus.as_mut_ptr(),
            base_gen.as_mut_ptr(),
            base_th.as_mut_ptr(),
            base_ang.as_mut_ptr(),
            &mut base_it,
            &mut base_kkt,
        )
    };
    if base_ok != 1 {
        unsafe {
            batch_exec_destroy(exec);
            batch_destroy(model);
        }
        return ScOtsN1Certification {
            topology_ok: topo.two_edge_preserved,
            base_converged: false,
            n_contingencies: k_cont,
            n_converged: 0,
            max_kkt: base_kkt,
        };
    }

    let mut out_ok = vec![0u8; k_cont];
    let mut out_meth = vec![0u8; k_cont];
    let mut out_it = vec![0i32; k_cont];
    let mut out_kkt = vec![f64::INFINITY; k_cont];
    if k_cont > 0 {
        let _ = unsafe {
            batch_solve_n1(
                model,
                exec,
                load_r.as_ptr(),
                base_bus.as_ptr(),
                base_gen.as_ptr(),
                base_th.as_ptr(),
                base_ang.as_ptr(),
                cuts.as_ptr(),
                k_cont,
                n_threads.max(1),
                mode as u32,
                out_ok.as_mut_ptr(),
                out_meth.as_mut_ptr(),
                out_it.as_mut_ptr(),
                out_kkt.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
    }
    unsafe {
        batch_exec_destroy(exec);
        batch_destroy(model);
    }

    let n_converged = out_ok.iter().filter(|&&v| v == 1).count();
    let max_kkt = out_kkt
        .iter()
        .copied()
        .fold(base_kkt, |acc, v| acc.max(v));
    ScOtsN1Certification {
        topology_ok: topo.two_edge_preserved,
        base_converged: true,
        n_contingencies: k_cont,
        n_converged,
        max_kkt,
    }
}

/// Result of checking whether opening `open_edges` satisfies SC-OTS topological security.
#[derive(Clone, Debug)]
pub struct ScOtsTopologyReport {
    pub connected: bool,
    pub num_components: usize,
    pub opened_a_bridge: bool,
    pub new_bridges: Vec<usize>,
    pub two_edge_preserved: bool,
}

/// Check 1-connectivity and 2-edge-connectivity preservation (zero new Tarjan bridges created)
/// for opening `open_edges` simultaneously.
pub fn check_scots_topology(
    n: usize,
    ends: &[[usize; 2]],
    open_edges: &[usize],
) -> ScOtsTopologyReport {
    let m = ends.len();
    let base_bridges = find_bridges(n, ends, None);
    let mut mask = vec![1u8; m];
    let mut opened_a_bridge = false;
    for &e in open_edges {
        if e < m {
            if base_bridges[e] {
                opened_a_bridge = true;
            }
            mask[e] = 0;
        }
    }
    let num_components = connected_components_masked(n, ends, &mask);
    let connected = num_components == 1;
    let new_bridges = if connected {
        new_bridges_created(n, ends, &base_bridges, open_edges)
    } else {
        Vec::new()
    };
    let two_edge_preserved = connected && !opened_a_bridge && new_bridges.is_empty();
    ScOtsTopologyReport {
        connected,
        num_components,
        opened_a_bridge,
        new_bridges,
        two_edge_preserved,
    }
}

/// Filter a list of candidate single-line outages into non-bridging contingencies on `active_mask`.
pub fn list_non_bridge_contingencies(
    n: usize,
    ends: &[[usize; 2]],
    active_mask: Option<&[u8]>,
) -> Vec<usize> {
    let bridges = find_bridges(n, ends, active_mask);
    let mut out = Vec::new();
    for e in 0..ends.len() {
        let is_active = active_mask.map_or(true, |m| m[e] != 0);
        if is_active && !bridges[e] {
            out.push(e);
        }
    }
    out
}
