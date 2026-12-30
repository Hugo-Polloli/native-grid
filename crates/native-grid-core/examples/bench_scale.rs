use native_grid_core::{
    audit_ac_opf, BatchOpfSolver, BranchAdmittance, OpfOptions, OpfSolver, PeriodInput,
};
use std::time::Instant;

struct SyntheticGrid {
    n: usize,
    ends: Vec<[usize; 2]>,
    buses: Vec<[f64; 6]>,
    lines: Vec<[f64; 9]>,
    gens_raw: Vec<[f64; 8]>,
    gens_scaled: Vec<[f64; 7]>,
    cost_scale: f64,
    load: Vec<[f64; 2]>,
    angle_bounds: Vec<[f64; 2]>,
}

fn build_synthetic_grid(rows: usize, cols: usize) -> SyntheticGrid {
    let n = rows * cols;
    let mut ends = Vec::with_capacity(n * 3);
    let mut lines = Vec::with_capacity(n * 3);
    let mut angle_bounds = Vec::with_capacity(n * 3);

    let mut seed: u64 = 0x517cc1b727220a95 ^ (n as u64);
    let mut next_u = || -> f64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let mut push_branch = |u: usize, v: usize, r: f64, x: f64, b: f64, tap: f64, shift: f64, rate: f64| {
        let y = BranchAdmittance::from_pi_model(r, x, b, tap, shift);
        ends.push([u, v]);
        lines.push(y.to_line_row(rate * rate));
        angle_bounds.push([-1.05, 1.05]);
    };

    for rr in 0..rows {
        for cc in 0..cols {
            let u = rr * cols + cc;
            if cc + 1 < cols {
                let v = rr * cols + (cc + 1);
                let r = 0.004 + 0.012 * next_u();
                let x = 0.03 + 0.08 * next_u();
                let b = 0.01 + 0.03 * next_u();
                let is_xfmr = (rr + cc) % 7 == 0;
                let tap = if is_xfmr { 0.96 + 0.08 * next_u() } else { 1.0 };
                let shift = if is_xfmr && (rr % 3 == 0) {
                    (next_u() - 0.5) * 0.06
                } else {
                    0.0
                };
                push_branch(u, v, r, x, b, tap, shift, 2.5);
                if (rr * 13 + cc * 7) % 7 == 0 {
                    push_branch(u, v, r * 1.05, x * 1.05, b, 1.0, 0.0, 2.5);
                }
            }
            if rr + 1 < rows {
                let v = (rr + 1) * cols + cc;
                let r = 0.004 + 0.012 * next_u();
                let x = 0.03 + 0.08 * next_u();
                let b = 0.01 + 0.03 * next_u();
                push_branch(u, v, r, x, b, 1.0, 0.0, 2.5);
            }
            if rr % 4 == 0 && cc % 4 == 0 {
                if rr + 2 < rows && cc + 2 < cols {
                    let v = (rr + 2) * cols + (cc + 2);
                    push_branch(u, v, 0.003, 0.025, 0.04, 1.0, 0.0, 3.5);
                }
                if rr + 4 < rows && cc + 3 < cols && (rr + cc) % 8 == 0 {
                    let v = (rr + 4) * cols + (cc + 3);
                    push_branch(u, v, 0.005, 0.04, 0.05, 1.0, 0.0, 3.5);
                }
            }
        }
    }

    let mut buses = Vec::with_capacity(n);
    let mut load = Vec::with_capacity(n);
    for i in 0..n {
        let (amin, amax) = if i == 0 {
            (0.0, 0.0)
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        };
        let gs = if i % 19 == 0 { 0.002 } else { 0.0 };
        let bs = if i % 11 == 0 { 0.015 } else { 0.0 };
        buses.push([gs, bs, 0.94, 1.06, amin, amax]);
        let pd = 0.03 + 0.06 * next_u();
        let qd = 0.008 + 0.02 * next_u();
        load.push([pd, qd]);
    }

    let cost_scale = 2000.0;
    let mut gens_raw = Vec::new();
    let mut gens_scaled = Vec::new();
    for i in 0..n {
        if i == 0 || i % 10 == 0 {
            let c2 = 40.0 + 160.0 * next_u();
            let c1 = 800.0 + 1400.0 * next_u();
            let pmax = 1.6;
            gens_raw.push([i as f64, 0.0, pmax, -0.8, 0.8, c2, c1, 0.0]);
            gens_scaled.push([
                i as f64,
                0.0,
                pmax,
                -0.8,
                0.8,
                c2 / cost_scale,
                c1 / cost_scale,
            ]);
        }
    }

    SyntheticGrid {
        n,
        ends,
        buses,
        lines,
        gens_raw,
        gens_scaled,
        cost_scale,
        load,
        angle_bounds,
    }
}

fn bench_scale_case(label: &str, rows: usize, cols: usize, n_periods: usize, batch_threads: usize) {
    let g = build_synthetic_grid(rows, cols);
    let m = g.ends.len();
    let ng = g.gens_scaled.len();
    let opts = OpfOptions {
        max_steps: 120,
        tol: 1e-8,
        ..OpfOptions::default()
    };

    // 1. Single-period OpfSolver (B=1) + in-place shunt-update re-solve
    let t_new0 = Instant::now();
    let mut solver = OpfSolver::new(&g.ends, &g.buses, &g.lines, &g.gens_scaled).unwrap();
    let t_new = t_new0.elapsed().as_secs_f64() * 1000.0;
    let sym = solver.shared_symbolic_plan();

    let mut bus_io = vec![[1.0, 0.0, -0.6, 0.0, 0.0, 0.0]; g.n];
    let mut gen_io = vec![[0.6, 0.1, 0.0, 0.0]; ng];
    let mut th_io = vec![[0.0; 2]; m];
    let mut ang_io: Vec<[f64; 3]> = g.angle_bounds.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();

    let t_s0 = Instant::now();
    let iters = solver
        .solve(&g.load, &mut bus_io, &mut gen_io, &mut th_io, Some(&mut ang_io), &opts)
        .unwrap();
    let t_single = t_s0.elapsed().as_secs_f64() * 1000.0;

    let ang_dual: Vec<f64> = ang_io.iter().map(|r| r[2]).collect();
    let rep = audit_ac_opf(
        &g.ends, &g.buses, &g.lines, &g.angle_bounds, &g.gens_raw, g.cost_scale, &g.load,
        &bus_io, &gen_io, &th_io, &ang_dual, None, None, None, None, 1e-6,
    );

    // Warm in-place shunt polish re-solve (zero symbolic rebuild!)
    let shunts_new: Vec<[f64; 2]> = g.buses.iter().map(|b| [b[0], b[1] + 0.005]).collect();
    let t_sh0 = Instant::now();
    solver.update_bus_shunts(&shunts_new).unwrap();
    let warm_opts = OpfOptions { push: 1e-3, ..opts };
    let it_warm = solver
        .solve(&g.load, &mut bus_io, &mut gen_io, &mut th_io, Some(&mut ang_io), &warm_opts)
        .unwrap();
    let t_warm = t_sh0.elapsed().as_secs_f64() * 1000.0;

    // 2. Multi-period parallel BatchOpfSolver (1x symbolic plan + T parallel periods)
    let t_bnew0 = Instant::now();
    let batch = BatchOpfSolver::new(&g.ends, &g.buses, &g.lines, &g.gens_scaled).unwrap();
    let t_bnew = t_bnew0.elapsed().as_secs_f64() * 1000.0;

    let loads: Vec<Vec<[f64; 2]>> = (0..n_periods)
        .map(|t| {
            let phase = (t as f64) / (n_periods.max(1) as f64) * std::f64::consts::TAU;
            let s = 0.90 + 0.14 * phase.sin();
            g.load.iter().map(|&[p, q]| [p * s, q * s]).collect()
        })
        .collect();
    let shunts_t: Vec<Vec<[f64; 2]>> = (0..n_periods)
        .map(|t| {
            let db = 0.003 * ((t % 4) as f64);
            g.buses.iter().map(|b| [b[0], b[1] + db]).collect()
        })
        .collect();
    let ang_lim: Vec<[f64; 3]> = g.angle_bounds.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
    let periods: Vec<PeriodInput<'_>> = (0..n_periods)
        .map(|t| PeriodInput {
            load: &loads[t],
            buses: None,
            bus_shunts: Some(&shunts_t[t]),
            lines: None,
            gens: None,
            hvdc: None,
            soft_tcrp: None,
            angle_limits: Some(&ang_lim),
            init_bus: None,
            init_gen: None,
            init_thermal: None,
            init_hvdc: None,
            opts: None,
        })
        .collect();

    let t_b0 = Instant::now();
    let outs = batch
        .solve_batch_with_threads(&periods, &opts, batch_threads, true)
        .unwrap();
    let t_batch = t_b0.elapsed().as_secs_f64() * 1000.0;

    let mut all_ok = true;
    let mut max_pf = 0.0f64;
    let mut max_kkt = 0.0f64;
    for (t, out) in outs.iter().enumerate() {
        let mut buses_t = g.buses.clone();
        for i in 0..g.n {
            buses_t[i][0] = shunts_t[t][i][0];
            buses_t[i][1] = shunts_t[t][i][1];
        }
        let r = audit_ac_opf(
            &g.ends, &buses_t, &g.lines, &g.angle_bounds, &g.gens_raw, g.cost_scale, &loads[t],
            &out.bus, &out.gen, &out.thermal, &out.angle_dual, None, None, None, None, 1e-6,
        );
        if !out.converged || !r.ok {
            all_ok = false;
        }
        max_pf = max_pf.max(r.pf);
        max_kkt = max_kkt.max(r.kkt);
    }

    // Batch warm re-solve (simulating shunt polish pass across all T periods!)
    let warm_periods: Vec<PeriodInput<'_>> = (0..n_periods)
        .map(|t| PeriodInput {
            load: &loads[t],
            buses: None,
            bus_shunts: Some(&shunts_t[(t + 1) % n_periods]),
            lines: None,
            gens: None,
            hvdc: None,
            soft_tcrp: None,
            angle_limits: Some(&ang_lim),
            init_bus: Some(&outs[t].bus),
            init_gen: Some(&outs[t].gen),
            init_thermal: Some(&outs[t].thermal),
            init_hvdc: None,
            opts: Some(warm_opts),
        })
        .collect();
    let t_bw0 = Instant::now();
    let wouts = batch
        .solve_batch_with_threads(&warm_periods, &opts, batch_threads, true)
        .unwrap();
    let t_batch_warm = t_bw0.elapsed().as_secs_f64() * 1000.0;
    let warm_ok = wouts.iter().all(|o| o.converged);

    let est_serial = (t_new + t_single) * (n_periods as f64);
    let speedup = est_serial / (t_bnew + t_batch);

    println!(
        "[{label}] n={} m={} g={} blks={} max_deg={} | B=1: new={t_new:.1}ms solve={t_single:.1}ms ({iters}it ok={} pf={:.2e}) warm_shunt={t_warm:.1}ms ({it_warm}it) | Batch(T={n_periods}, {batch_threads}w): plan={t_bnew:.1}ms cold={t_batch:.1}ms ({:.1}ms/p, {speedup:.2}x vs serial, ok={all_ok} max_pf={max_pf:.2e} max_kkt={max_kkt:.2e}) warm_shunt_batch={t_batch_warm:.1}ms ({:.1}ms/p, ok={warm_ok})",
        g.n, m, ng, sym.total_blocks, sym.max_deg, rep.ok, rep.pf,
        t_batch / (n_periods as f64),
        t_batch_warm / (n_periods as f64),
    );
}

fn main() {
    bench_scale_case("1.6k", 40, 40, 18, 8);
    bench_scale_case("6.0k", 78, 78, 18, 8);
    bench_scale_case("20.0k", 142, 142, 18, 8);
}
