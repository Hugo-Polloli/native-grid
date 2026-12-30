//! Run a complete preventive security study with direct Rust solver calls.
mod dispatch;
mod flow;
mod receipt;

use dispatch::{Dispatch, Preventive};
use flow::Schedule;
use native_grid_core::{find_bridges, pglib::PglibCase as Case};
use native_grid_pf::{Complex as C, Options, PowerFlow, Source};
use native_grid_scopf::{ContingencyStatus, DcLodfScreener};
use std::path::PathBuf;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../cases/pglib_opf_case1888_rte.m")
    });
    let output = args.next().map(PathBuf::from);
    if args.next().is_some() {
        return Err("usage: security [case.m [new-output-directory]]".into());
    }
    let threads = 8;
    let total = Instant::now();
    let case: Case = std::fs::read_to_string(path)?.parse()?;
    let lines = case.lines();
    let grid = flow::network(&case)?;
    let schedule = Schedule::new(&case)?;
    let n = case.buses.len();
    let m = lines.len();
    println!(
        "grid ms={:.3} buses={n} lines={m} generators={} gap_mw={:.3} slack={}",
        ms(total),
        case.generators.len(),
        schedule.initial_gap,
        case.bus_numbers[schedule.slack]
    );

    let t = Instant::now();
    let mut pf = PowerFlow::new(&grid);
    let opts = Options {
        reactive_limits: true,
        ..Default::default()
    };
    let base = pf.solve(&schedule.buses, None, None, opts)?;
    let check = flow::check(&case, &schedule, &base, None)?;
    if check.generation > 1e-8 {
        return Err("generator outside limits at the base flow".into());
    }
    println!("power_flow ms={:.3} iterations={} limited={} mismatch={:.4e} voltage_excess_pu={:.6} mva_excess={:.4}",
        ms(t),base.iterations, base.limited.iter().filter(|&&q| q != 0).count(),check.mismatch,
        check.voltage,check.mva*case.base_mva);

    let t = Instant::now();
    let bridges = find_bridges(n, &case.ends, None);
    let mesh: Vec<_> = (0..m).filter(|&e| !bridges[e]).collect();
    if mesh.len() < 64 {
        return Err("the study needs 64 non-bridge branches".into());
    }
    // Include the four preventive contingencies, then sample the rest at
    // equal intervals in original order, before computing any outage flows.
    let mut cuts = mesh[..4].to_vec();
    cuts.extend((0..60).map(|k| mesh[4 + k * (mesh.len() - 4) / 60]));
    let screen = grid.screen(&schedule.buses, &base.voltage, &cuts, opts, threads);
    let mut mismatch = 0_f64;
    let mut violations = 0;
    for (&e, result) in cuts.iter().zip(&screen) {
        let flow = result
            .as_ref()
            .map_err(|why| format!("outage {e}: {why}"))?;
        let check = flow::check(&case, &schedule, flow, Some(e))?;
        mismatch = mismatch.max(check.mismatch);
        violations += usize::from(check.violated());
    }
    println!(
        "screen ms={:.3} converged={} violations={violations} mismatch={mismatch:.4e}",
        ms(t),
        screen.len()
    );

    let t = Instant::now();
    // The DC screen uses the series susceptance without a tap correction.
    // AC flows retain both the tap magnitude and phase.
    let b: Vec<_> = case
        .pi
        .iter()
        .map(|&[r, x, ..]| x / (r * r + x * x))
        .collect();
    let dc = DcLodfScreener::new(n, &case.ends, &b, None, Some(case.slack))?;
    let leverage = dc.all_branch_leverage()?;
    let trace = leverage.iter().map(|x| x.leverage).sum::<f64>();
    let trace_error = (trace - (n - dc.n_components()) as f64).abs();
    let islands = leverage
        .iter()
        .filter(|x| x.status == ContingencyStatus::Islanding)
        .count();
    if !trace_error.is_finite()
        || trace_error > 1e-8
        || bridges
            .iter()
            .zip(&leverage)
            .any(|(&bridge, z)| bridge && z.status != ContingencyStatus::Islanding)
    {
        return Err("invalid outage map".into());
    }
    println!(
        "leverage ms={:.3} branches={} islanding={islands} trace_error={trace_error:.4e}",
        ms(t),
        leverage.len()
    );

    let t = Instant::now();
    let opf = Dispatch::solve(&case, &lines, &schedule, &base)?;
    println!(
        "opf ms={:.3} iterations={} cost={:.6} kkt={:.4e}",
        ms(t),
        opf.iterations,
        opf.audit.cost,
        opf.audit.kkt
    );
    let t = Instant::now();
    let sensitivity = opf
        .point(&case, &lines)
        .sensitivities()
        .map_err(|e| format!("sensitivity failure: {e:?}"))?;
    let ranking = sensitivity.ranked_openings();
    let best = *ranking.first().ok_or("no admissible openings")?;
    println!(
        "sensitivity ms={:.3} prices={} voltages={} candidates={} first={} estimate={:.5}",
        ms(t),
        sensitivity
            .nodal
            .iter()
            .filter(|z| z.d_lmp_d_p.is_some())
            .count(),
        sensitivity
            .nodal
            .iter()
            .filter(|z| z.d_vm_d_q.is_some())
            .count(),
        ranking.len(),
        best,
        sensitivity.branches[best].predicted_delta_cost().unwrap()
    );

    let t = Instant::now();
    let preventive = Preventive::solve(&case, &lines, &cuts[..4], threads)?;
    println!("preventive ms={:.3} solve_ms={:.3} scenarios={} generators={} iterations={} cost={:.6} kkt={:.4e}",
        ms(t),preventive.solve_ms,1+preventive.cuts.len(),preventive.generators.len(),
        preventive.iterations,preventive.cost,preventive.residual);

    let t = Instant::now();
    let secure = preventive
        .solver
        .solution(0)
        .ok_or("missing preventive dispatch")?;
    let voltage: Vec<_> = secure
        .bus
        .iter()
        .map(|b| C::new(b[1].cos(), b[1].sin()) * b[0])
        .collect();
    // PGLib contains no subtransient machine data. Each online unit here
    // contributes an illustrative positive-sequence impedance on the grid base.
    let sources: Vec<_> = case
        .generators
        .iter()
        .map(|g| Source {
            bus: g[0] as usize,
            impedance: C::new(0.01, 0.2),
        })
        .collect();
    let bus = (0..n)
        .max_by(|&a, &b| case.load[a][0].total_cmp(&case.load[b][0]))
        .unwrap();
    let fault = grid.three_phase_fault(&sources, &voltage, bus, C::ZERO)?;
    let probes = [bus, case.slack, schedule.slack];
    let sweep = grid.impedance_sweep(&sources, &[1., 3., 5., 7., 11., 13.], &probes)?;
    let error = sweep
        .iter()
        .map(|z| z.backward_error)
        .fold(fault.driving_point.backward_error, f64::max);
    if error > 1e-12
        || !error.is_finite()
        || fault.voltage[bus].norm() > 1e-10
        || (sweep[0].value * fault.current - voltage[bus]).norm() > 1e-10
    {
        return Err("fault or harmonic residual failed".into());
    }
    println!(
        "impedance ms={:.3} fault_bus={} current_pu={:.8} points={} backward_error={error:.4e}",
        ms(t),
        case.bus_numbers[bus],
        fault.current.norm(),
        sweep.len()
    );
    println!("total ms={:.3}", ms(total));
    if let Some(dir) = output {
        let out = receipt::Receipt(&dir);
        out.flows(&schedule, &base, &cuts, &screen)?;
        out.network(&leverage, &sensitivity)?;
        out.dispatch(&opf, &preventive)?;
        out.fault(&fault, &sweep)?;
    }
    Ok(())
}
