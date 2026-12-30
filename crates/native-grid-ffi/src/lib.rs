//! `native-grid-ffi`: unified C ABI `cdylib` (`native_grid.dll`) exposing the Rust
//! power-grid engines with full null/bounds validation and `catch_unwind` panic isolation.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::Arc;

#[cfg(any(feature = "native-lu", feature = "native-hsl"))]
mod buffers;
#[cfg(feature = "native-hsl")]
mod curvature;
#[cfg(feature = "native-lu")]
mod power_flow;

use native_grid_core::batch::{BatchOpfSolver as CoreBatchOpfSolver, PeriodInput};
use native_grid_core::opf::{self, Grid as OpfGrid};
use native_grid_core::plan::fast_min_fill_and_postorder;
use native_grid_core::topology::{connected_components, find_bridges};
use native_grid_core::types::{BranchAdmittance, HvdcSpec, OpfOptions, SoftTcrpConfig, V};
use native_grid_core::OpfSolver as CoreOpfSolver;
use native_grid_mp::{
    mp_create, mp_destroy, mp_get_bus_pq_slacks, mp_get_energy_window_state, mp_get_hvdc_state,
    mp_get_thermal_slacks, mp_num_ramps, mp_order, mp_set_bus_period_shunts, mp_set_bus_pq_soft,
    mp_set_deadline_s, mp_set_dt_periods, mp_set_energy_windows, mp_set_gen_period_bounds,
    mp_set_hvdc, mp_set_hvdc_state, mp_set_lines_period, mp_set_ramp_asymmetric,
    mp_set_thermal_soft, mp_solve, mp_solve_anchor, mp_transformer_start, mp_warmstart_decoupled,
    MpGrid,
};
use native_grid_ots::{
    assemble_multi_period_bus_shunts, check_scots_topology, compute_discrete_sensitivities,
    compute_discrete_sensitivities_ex, compute_first_order_sensitivity,
    compute_multi_period_sensitivities_into, project_c3_shunts_from_q_mismatch,
    rank_multi_period_c3_moves, recompute_admittance_c3, recompute_multi_period_admittance_c3,
    select_c3_greedy_batch_steps, C3DiscreteControlConfig, C3ShuntSpec, C3TransformerSpec,
    MultiPeriodMoveCandidate, PeriodSlice,
};
use native_grid_scopf::{
    batch_create, batch_destroy, batch_exec_create, batch_exec_destroy, batch_solve_base,
    batch_solve_n1, batch_stats, create_arrowhead_scopf, destroy_arrowhead_scopf,
    solve_arrowhead_scopf, ArrowheadScopf, BatchExecutor, ContingencyStatus, DcLodfScreener,
    ScreenConfig, ScreenReport, SharedModel, SparseLodfMatrix,
};

pub const NG_ABI_VERSION: u32 = 3;

pub const NG_FEAT_BUS_PQ_SOFT: u64 = 1 << 0;
pub const NG_FEAT_HVDC: u64 = 1 << 1;
pub const NG_FEAT_MP_EXTENDED: u64 = 1 << 2;
pub const NG_FEAT_DISCRETE_EX: u64 = 1 << 3;
pub const NG_FEAT_BATCH_OPF: u64 = 1 << 4;
pub const NG_FEAT_DC_LODF: u64 = 1 << 5;
pub const NG_FEAT_C3_MULTI_PERIOD_OTS: u64 = 1 << 6;
pub const NG_FEAT_AC_PI_REFINEMENT: u64 = 1 << 7;
pub const NG_FEAT_TERMINAL_LIMITS: u64 = 1 << 8;
pub const NG_FEAT_POWER_FLOW: u64 = 1 << 9;
pub const NG_FEAT_SELECTED_INV: u64 = 1 << 10;

// ============================================================================
// 0. Common Metadata, Ordering, Connectivity & Tarjan Bridges
// ============================================================================

#[no_mangle]
pub extern "C" fn ng_abi_version() -> u32 {
    NG_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn ng_abi_features() -> u64 {
    NG_FEAT_BUS_PQ_SOFT
        | NG_FEAT_HVDC
        | NG_FEAT_MP_EXTENDED
        | NG_FEAT_DISCRETE_EX
        | NG_FEAT_BATCH_OPF
        | NG_FEAT_DC_LODF
        | NG_FEAT_C3_MULTI_PERIOD_OTS
        | NG_FEAT_AC_PI_REFINEMENT
        | NG_FEAT_TERMINAL_LIMITS
        | if cfg!(feature = "native-lu") { NG_FEAT_POWER_FLOW } else { 0 }
        | if cfg!(feature = "native-hsl") { NG_FEAT_SELECTED_INV } else { 0 }
}

#[no_mangle]
pub unsafe extern "C" fn ng_connected_components(
    n: usize,
    m: usize,
    edges: *const [usize; 2],
) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        if m > 0 && edges.is_null() {
            return usize::MAX;
        }
        let sl = if m == 0 {
            &[]
        } else {
            slice::from_raw_parts(edges, m)
        };
        connected_components(n, sl)
    }))
    .unwrap_or(usize::MAX)
}

#[no_mangle]
pub unsafe extern "C" fn ng_find_bridges(
    n: usize,
    m: usize,
    edges: *const [usize; 2],
    active_mask: *const u8,
    out_is_bridge: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if m == 0 {
            return 0;
        }
        if edges.is_null() || out_is_bridge.is_null() {
            return -1;
        }
        let sl = slice::from_raw_parts(edges, m);
        let mask = if active_mask.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(active_mask, m))
        };
        let bridges = find_bridges(n, sl, mask);
        let out = slice::from_raw_parts_mut(out_is_bridge, m);
        for e in 0..m {
            out[e] = u8::from(bridges[e]);
        }
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_order(n: usize, m: usize, edges: *const [usize; 2], out: *mut usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if n == 0 || out.is_null() {
            return;
        }
        let out_sl = slice::from_raw_parts_mut(out, n);
        if m > 0 && edges.is_null() {
            for (i, slot) in out_sl.iter_mut().enumerate() {
                *slot = i;
            }
            return;
        }
        let sl = if m == 0 {
            &[]
        } else {
            slice::from_raw_parts(edges, m)
        };
        if sl.iter().any(|&[a, b]| a >= n || b >= n) {
            for (i, slot) in out_sl.iter_mut().enumerate() {
                *slot = i;
            }
            return;
        }
        let rank = fast_min_fill_and_postorder(n, sl);
        out_sl.copy_from_slice(&rank);
    }));
}

// ============================================================================
// 1. Single-Period Continuous AC-OPF + 2-Tier Elastic TCRP (`native-grid-core`)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn ng_opf_create(
    n: usize,
    m: usize,
    g: usize,
    ends_in: *const [usize; 2],
    buses: *const [f64; 6],
    lines_in: *const [f64; 9],
    gen: *const [f64; 7],
) -> *mut OpfGrid {
    opf::create(n, m, g, ends_in, buses, lines_in, gen)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_destroy(grid: *mut OpfGrid) {
    opf::destroy(grid);
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_set_thermal_soft(grid: *mut OpfGrid, cfg: *const [f64; 3]) -> i32 {
    opf::set_thermal_soft(grid, cfg)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_set_voltage_soft(grid: *mut OpfGrid, cfg: *const [f64; 3]) -> i32 {
    opf::set_voltage_soft(grid, cfg)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_get_thermal_slacks(
    grid: *const OpfGrid,
    out: *mut [f64; 4],
) -> i32 {
    opf::get_thermal_slacks(grid, out)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_get_voltage_slacks(
    grid: *const OpfGrid,
    out: *mut [f64; 10],
) -> i32 {
    opf::get_voltage_slacks(grid, out)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_set_bus_pq_soft(
    grid: *mut OpfGrid,
    cfg: *const [f64; 6],
) -> i32 {
    opf::set_bus_pq_soft(grid, cfg)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_get_bus_pq_slacks(
    grid: *const OpfGrid,
    out: *mut [f64; 16],
) -> i32 {
    opf::get_bus_pq_slacks(grid, out)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_set_hvdc(
    grid: *mut OpfGrid,
    n_dc: usize,
    dc_ends: *const [usize; 2],
    dc_params: *const [f64; 12],
) -> i32 {
    opf::set_hvdc(grid, n_dc, dc_ends, dc_params)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_get_hvdc_aux(
    grid: *const OpfGrid,
    out: *mut [f64; 8],
) -> i32 {
    opf::get_hvdc_aux(grid, out)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_transformer_start(
    grid: *const OpfGrid,
    log_tap: *const f64,
    shift_rad: *const f64,
    slack_ranked: usize,
    vm_out: *mut f64,
    va_out: *mut f64,
) -> i32 {
    opf::transformer_start(grid, log_tap, shift_rad, slack_ranked, vm_out, va_out)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_transformer_start_standalone(
    n: usize,
    m: usize,
    edges: *const [usize; 2],
    weights: *const f64,
    log_tap: *const f64,
    shift_rad: *const f64,
    slack: usize,
    vm_out: *mut f64,
    va_out: *mut f64,
) -> i32 {
    opf::transformer_start_standalone(
        n, m, edges, weights, log_tap, shift_rad, slack, vm_out, va_out,
    )
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_solve(
    grid: *mut OpfGrid,
    load: *const [f64; 2],
    bus: *mut [f64; 6],
    gen: *mut V,
    thermal: *mut [f64; 2],
    steps: usize,
    damping: f64,
    tol: f64,
    push: f64,
    trace: *mut f64,
    limits: *mut [f64; 3],
    recovery: u8,
) -> i32 {
    opf::solve(
        grid, load, bus, gen, thermal, steps, damping, tol, push, trace, limits, recovery,
    )
}

#[no_mangle]
pub unsafe extern "C" fn ng_opf_solve_ext(
    grid: *mut OpfGrid,
    load: *const [f64; 2],
    bus: *mut [f64; 6],
    gen: *mut V,
    thermal: *mut [f64; 2],
    steps: usize,
    damping: f64,
    tol: f64,
    push: f64,
    trace: *mut f64,
    limits: *mut [f64; 3],
    recovery: u8,
    hvdc_io: *mut [f64; 6],
) -> i32 {
    opf::solve_ext(
        grid, load, bus, gen, thermal, steps, damping, tol, push, trace, limits, recovery, hvdc_io,
    )
}

/// Propose a hard-OPF price and reactive balance refinement. A return value
/// of zero only confirms that the buffers were processed. Audit separately.
///
/// # Safety
/// All buffers must be valid, non-overlapping arrays of the declared length.
/// Bus and load arrays have length n, line arrays m, and generator arrays g.
#[no_mangle]
pub unsafe extern "C" fn ng_opf_polish_hard(
    n: usize,
    m: usize,
    g: usize,
    ends: *const [usize; 2],
    buses: *const [f64; 6],
    lines: *const [f64; 9],
    pi: *const [f64; 6],
    gens_scaled: *const [f64; 7],
    load: *const [f64; 2],
    bus: *mut [f64; 6],
    gen: *mut [f64; 4],
    thermal: *const [f64; 2],
    angle: *const f64,
    tol: f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0
            || m == 0
            || g == 0
            || ends.is_null()
            || buses.is_null()
            || lines.is_null()
            || pi.is_null()
            || gens_scaled.is_null()
            || load.is_null()
            || bus.is_null()
            || gen.is_null()
            || thermal.is_null()
            || angle.is_null()
        {
            return -1;
        }
        let result = native_grid_core::polish::polish_hard(
            slice::from_raw_parts(ends, m),
            slice::from_raw_parts(buses, n),
            slice::from_raw_parts(lines, m),
            slice::from_raw_parts(pi, m),
            slice::from_raw_parts(gens_scaled, g),
            slice::from_raw_parts(load, n),
            slice::from_raw_parts_mut(bus, n),
            slice::from_raw_parts_mut(gen, g),
            slice::from_raw_parts(thermal, m),
            slice::from_raw_parts(angle, m),
            tol,
        );
        if result.is_ok() {
            0
        } else {
            -1
        }
    }))
    .unwrap_or(-1)
}

fn write_audit(out: &mut [f64], rep: native_grid_core::KktAuditReport) -> i32 {
    out[0] = if rep.ok { 1.0 } else { 0.0 };
    out[1] = rep.cost;
    out[2] = rep.thermal_penalty;
    out[3] = rep.voltage_penalty;
    out[4] = rep.total_cost;
    out[5] = rep.kkt;
    out[6] = rep.pf;
    out[7] = rep.stationarity;
    out[8] = rep.fb_box;
    out[9] = rep.fb_line;
    out[10] = rep.fb_angle;
    out[11] = rep.ineq;
    out[12] = rep.angle_violation;
    out[13] = rep.max_thermal_overload_pu;
    out[14] = rep.max_voltage_violation_pu;
    if rep.ok {
        1
    } else {
        0
    }
}

/// Audit a hard MATPOWER case with raw series, charging and tap data.
///
/// # Safety
/// All arrays must be non-overlapping and valid for the specified row
/// counts n, m and g. out_metrics must hold at least 15 doubles.
#[no_mangle]
pub unsafe extern "C" fn ng_opf_audit_pi(
    n: usize,
    m: usize,
    g: usize,
    ends: *const [usize; 2],
    buses: *const [f64; 6],
    lines: *const [f64; 6],
    angle_bounds: *const [f64; 2],
    gens_raw: *const [f64; 8],
    cost_scale: f64,
    load: *const [f64; 2],
    bus_sol: *const [f64; 6],
    gen_sol: *const [f64; 4],
    thermal_sol: *const [f64; 2],
    angle_dual: *const f64,
    tol: f64,
    out_metrics: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0
            || m == 0
            || g == 0
            || ends.is_null()
            || buses.is_null()
            || lines.is_null()
            || angle_bounds.is_null()
            || gens_raw.is_null()
            || load.is_null()
            || bus_sol.is_null()
            || gen_sol.is_null()
            || thermal_sol.is_null()
            || angle_dual.is_null()
            || out_metrics.is_null()
        {
            return -1;
        }
        let rep = native_grid_core::audit::audit_pi(
            slice::from_raw_parts(ends, m),
            slice::from_raw_parts(buses, n),
            slice::from_raw_parts(lines, m),
            slice::from_raw_parts(angle_bounds, m),
            slice::from_raw_parts(gens_raw, g),
            cost_scale,
            slice::from_raw_parts(load, n),
            slice::from_raw_parts(bus_sol, n),
            slice::from_raw_parts(gen_sol, g),
            slice::from_raw_parts(thermal_sol, m),
            slice::from_raw_parts(angle_dual, m),
            tol,
        );
        write_audit(slice::from_raw_parts_mut(out_metrics, 15), rep)
    }))
    .unwrap_or(-1)
}

/// Audit hard per-terminal AC constraints with separate power and current terms.
///
/// # Safety
/// All arrays must be non-overlapping and valid for n buses, m lines and g
/// generators. limits holds m rows [a_f, b_f, a_t, b_t]. out_metrics holds 15 doubles.
#[no_mangle]
pub unsafe extern "C" fn ng_opf_audit_terminals(
    n: usize, m: usize, g: usize,
    ends: *const [usize; 2], buses: *const [f64; 6], lines: *const [f64; 9],
    limits: *const [f64; 4], angle_bounds: *const [f64; 2], gens_raw: *const [f64; 8],
    cost_scale: f64, load: *const [f64; 2], bus_sol: *const [f64; 6],
    gen_sol: *const [f64; 4], thermal_sol: *const [f64; 2],
    angle_dual: *const f64, tol: f64, out_metrics: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0 || m == 0 || g == 0 || ends.is_null() || buses.is_null()
            || lines.is_null() || limits.is_null() || angle_bounds.is_null()
            || gens_raw.is_null() || load.is_null() || bus_sol.is_null()
            || gen_sol.is_null() || thermal_sol.is_null() || angle_dual.is_null()
            || out_metrics.is_null()
        {
            return -1;
        }
        let report = native_grid_core::audit::audit_terminals(
            slice::from_raw_parts(ends, m), slice::from_raw_parts(buses, n),
            slice::from_raw_parts(lines, m), slice::from_raw_parts(limits, m),
            slice::from_raw_parts(angle_bounds, m), slice::from_raw_parts(gens_raw, g),
            cost_scale, slice::from_raw_parts(load, n), slice::from_raw_parts(bus_sol, n),
            slice::from_raw_parts(gen_sol, g), slice::from_raw_parts(thermal_sol, m),
            slice::from_raw_parts(angle_dual, m), tol,
        );
        write_audit(slice::from_raw_parts_mut(out_metrics, 15), report)
    }))
    .unwrap_or(-1)
}

/// Set hard terminal ratings, or pass NULL to restore the branch ratings.
///
/// # Safety
/// solver must be an exclusive live handle and any nonnull limits table must
/// contain m rows of four doubles in original branch order.
#[no_mangle]
pub unsafe extern "C" fn ng_opfs_set_terminal_limits(
    solver: *mut FfiOpfSolver, m: usize, limits: *const [f64; 4],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() || m != (*solver).m { return -1; }
        let rows = if limits.is_null() { None } else { Some(slice::from_raw_parts(limits, m)) };
        if (*solver).inner.set_terminal_limits(rows).is_ok() { 0 } else { -1 }
    }))
    .unwrap_or(-1)
}

/// Independent pure-Rust float64 KKT & TCRP audit exposed via C ABI.
/// Writes 15 f64 metrics into `out_metrics`:
/// `[ok(0/1), cost, thermal_penalty, voltage_penalty, total_cost, kkt, pf, stationarity,
///   fb_box, fb_line, fb_angle, ineq, angle_violation, max_th_overload_pu, max_v_viol_pu]`.
#[no_mangle]
pub unsafe extern "C" fn ng_opf_audit(
    n: usize,
    m: usize,
    g: usize,
    ends: *const [usize; 2],
    buses: *const [f64; 6],
    lines: *const [f64; 9],
    angle_bounds: *const [f64; 2],
    gens_raw: *const [f64; 8],
    cost_scale: f64,
    load: *const [f64; 2],
    bus_sol: *const [f64; 6],
    gen_sol: *const [f64; 4],
    thermal_sol: *const [f64; 2],
    angle_dual: *const f64,
    thermal_tcrp: *const [f64; 3],
    thermal_slacks: *const [f64; 4],
    voltage_tcrp: *const [f64; 3],
    voltage_slacks: *const [f64; 10],
    tol: f64,
    out_metrics: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0
            || m == 0
            || g == 0
            || ends.is_null()
            || buses.is_null()
            || lines.is_null()
            || angle_bounds.is_null()
            || gens_raw.is_null()
            || load.is_null()
            || bus_sol.is_null()
            || gen_sol.is_null()
            || thermal_sol.is_null()
            || angle_dual.is_null()
            || out_metrics.is_null()
        {
            return -1;
        }
        let rep = native_grid_core::audit_ac_opf(
            slice::from_raw_parts(ends, m),
            slice::from_raw_parts(buses, n),
            slice::from_raw_parts(lines, m),
            slice::from_raw_parts(angle_bounds, m),
            slice::from_raw_parts(gens_raw, g),
            cost_scale,
            slice::from_raw_parts(load, n),
            slice::from_raw_parts(bus_sol, n),
            slice::from_raw_parts(gen_sol, g),
            slice::from_raw_parts(thermal_sol, m),
            slice::from_raw_parts(angle_dual, m),
            if thermal_tcrp.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(thermal_tcrp, m))
            },
            if thermal_slacks.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(thermal_slacks, m))
            },
            if voltage_tcrp.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(voltage_tcrp, n))
            },
            if voltage_slacks.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(voltage_slacks, n))
            },
            tol,
        );
        write_audit(slice::from_raw_parts_mut(out_metrics, 15), rep)
    }))
    .unwrap_or(-1)
}

/// Extended independent pure-Rust float64 KKT auditor supporting thermal/voltage TCRP,
/// elastic bus P/Q mismatch slacks, and native HVDC links (all arrays in ORIGINAL order).
/// Writes 21 f64 metrics into `out_metrics`:
/// `[0..15]`: identical to `ng_opf_audit`
/// `[15..21]`: `[bus_p_penalty, bus_q_penalty, hvdc_cost, fb_hvdc, max_bus_p_mismatch_pu, max_bus_q_mismatch_pu]`.
#[no_mangle]
pub unsafe extern "C" fn ng_opf_audit_ex(
    n: usize,
    m: usize,
    g: usize,
    n_dc: usize,
    ends: *const [usize; 2],
    buses: *const [f64; 6],
    lines: *const [f64; 9],
    angle_bounds: *const [f64; 2],
    gens_raw: *const [f64; 8],
    cost_scale: f64,
    load: *const [f64; 2],
    bus_sol: *const [f64; 6],
    gen_sol: *const [f64; 4],
    thermal_sol: *const [f64; 2],
    angle_dual: *const f64,
    thermal_tcrp: *const [f64; 3],
    thermal_slacks: *const [f64; 4],
    voltage_tcrp: *const [f64; 3],
    voltage_slacks: *const [f64; 10],
    bus_pq_tcrp: *const [f64; 6],
    bus_pq_slacks: *const [f64; 16],
    hvdc_ends: *const [usize; 2],
    hvdc_params: *const [f64; 12],
    hvdc_sol: *const [f64; 6],
    hvdc_aux: *const [f64; 8],
    tol: f64,
    out_metrics: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0
            || m == 0
            || g == 0
            || ends.is_null()
            || buses.is_null()
            || lines.is_null()
            || angle_bounds.is_null()
            || gens_raw.is_null()
            || load.is_null()
            || bus_sol.is_null()
            || gen_sol.is_null()
            || thermal_sol.is_null()
            || angle_dual.is_null()
            || out_metrics.is_null()
            || (n_dc > 0 && (hvdc_ends.is_null() || hvdc_params.is_null() || hvdc_sol.is_null()))
        {
            return -1;
        }
        let rep = native_grid_core::audit_ac_opf_ext(
            slice::from_raw_parts(ends, m),
            slice::from_raw_parts(buses, n),
            slice::from_raw_parts(lines, m),
            slice::from_raw_parts(angle_bounds, m),
            slice::from_raw_parts(gens_raw, g),
            cost_scale,
            slice::from_raw_parts(load, n),
            slice::from_raw_parts(bus_sol, n),
            slice::from_raw_parts(gen_sol, g),
            slice::from_raw_parts(thermal_sol, m),
            slice::from_raw_parts(angle_dual, m),
            if thermal_tcrp.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(thermal_tcrp, m))
            },
            if thermal_slacks.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(thermal_slacks, m))
            },
            if voltage_tcrp.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(voltage_tcrp, n))
            },
            if voltage_slacks.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(voltage_slacks, n))
            },
            if bus_pq_tcrp.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(bus_pq_tcrp, n))
            },
            if bus_pq_slacks.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(bus_pq_slacks, n))
            },
            if n_dc == 0 {
                None
            } else {
                Some(slice::from_raw_parts(hvdc_ends, n_dc))
            },
            if n_dc == 0 {
                None
            } else {
                Some(slice::from_raw_parts(hvdc_params, n_dc))
            },
            if n_dc == 0 {
                None
            } else {
                Some(slice::from_raw_parts(hvdc_sol, n_dc))
            },
            if n_dc == 0 || hvdc_aux.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(hvdc_aux, n_dc))
            },
            tol,
        );
        let out = slice::from_raw_parts_mut(out_metrics, 21);
        out[0] = if rep.ok { 1.0 } else { 0.0 };
        out[1] = rep.cost;
        out[2] = rep.thermal_penalty;
        out[3] = rep.voltage_penalty;
        out[4] = rep.total_cost;
        out[5] = rep.kkt;
        out[6] = rep.pf;
        out[7] = rep.stationarity;
        out[8] = rep.fb_box;
        out[9] = rep.fb_line;
        out[10] = rep.fb_angle;
        out[11] = rep.ineq;
        out[12] = rep.angle_violation;
        out[13] = rep.max_thermal_overload_pu;
        out[14] = rep.max_voltage_violation_pu;
        out[15] = rep.bus_p_penalty;
        out[16] = rep.bus_q_penalty;
        out[17] = rep.hvdc_cost;
        out[18] = rep.fb_hvdc;
        out[19] = rep.max_bus_p_mismatch_pu;
        out[20] = rep.max_bus_q_mismatch_pu;
        if rep.ok { 1 } else { 0 }
    }))
    .unwrap_or(-1)
}

// ============================================================================
// 1B. In-Place Updatable OpfSolver Handle (Zero SymbolicPlan Rebuild)
// ============================================================================

/// Opaque wrapper around `native_grid_core::OpfSolver` exposing zero-rebuild in-place
/// `update_buses`, `update_bus_shunts`, `update_lines`, `update_gens`, and single-build HVDC.
pub struct FfiOpfSolver {
    inner: CoreOpfSolver,
    n: usize,
    m: usize,
    g: usize,
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_create(
    n: usize,
    m: usize,
    g: usize,
    n_dc: usize,
    ends: *const [usize; 2],
    buses: *const [f64; 6],
    lines: *const [f64; 9],
    gens: *const [f64; 7],
    dc_ends: *const [usize; 2],
    dc_params: *const [f64; 12],
) -> *mut FfiOpfSolver {
    catch_unwind(AssertUnwindSafe(|| {
        if n <= 1
            || m == 0
            || g == 0
            || ends.is_null()
            || buses.is_null()
            || lines.is_null()
            || gens.is_null()
            || (n_dc > 0 && (dc_ends.is_null() || dc_params.is_null()))
        {
            return std::ptr::null_mut();
        }
        let ends_sl = slice::from_raw_parts(ends, m);
        let buses_sl = slice::from_raw_parts(buses, n);
        let lines_sl = slice::from_raw_parts(lines, m);
        let gens_sl = slice::from_raw_parts(gens, g);
        let solver_res = if n_dc == 0 {
            CoreOpfSolver::new(ends_sl, buses_sl, lines_sl, gens_sl)
        } else {
            let de_sl = slice::from_raw_parts(dc_ends, n_dc);
            let dp_sl = slice::from_raw_parts(dc_params, n_dc);
            let hvdc: Vec<HvdcSpec> = (0..n_dc)
                .map(|d| HvdcSpec::from_raw(de_sl[d], dp_sl[d]))
                .collect();
            CoreOpfSolver::new_with_hvdc(ends_sl, buses_sl, lines_sl, gens_sl, &hvdc)
        };
        match solver_res {
            Ok(inner) => Box::into_raw(Box::new(FfiOpfSolver { inner, n, m, g })),
            Err(_) => std::ptr::null_mut(),
        }
    }))
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_destroy(solver: *mut FfiOpfSolver) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !solver.is_null() {
            drop(Box::from_raw(solver));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_plan_id(solver: *const FfiOpfSolver) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() {
            return 0;
        }
        let sym = (*solver).inner.shared_symbolic_plan();
        Arc::as_ptr(&sym) as usize
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_update_buses(
    solver: *mut FfiOpfSolver,
    buses: *const [f64; 6],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() || buses.is_null() {
            return -1;
        }
        let s = &mut *solver;
        let sl = slice::from_raw_parts(buses, s.n);
        if s.inner.update_buses(sl).is_ok() { 0 } else { -1 }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_update_bus_shunts(
    solver: *mut FfiOpfSolver,
    shunts: *const [f64; 2],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() || shunts.is_null() {
            return -1;
        }
        let s = &mut *solver;
        let sl = slice::from_raw_parts(shunts, s.n);
        if s.inner.update_bus_shunts(sl).is_ok() { 0 } else { -1 }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_update_lines(
    solver: *mut FfiOpfSolver,
    lines: *const [f64; 9],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() || lines.is_null() {
            return -1;
        }
        let s = &mut *solver;
        let sl = slice::from_raw_parts(lines, s.m);
        if s.inner.update_lines(sl).is_ok() { 0 } else { -1 }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_update_gens(
    solver: *mut FfiOpfSolver,
    gens: *const [f64; 7],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() || gens.is_null() {
            return -1;
        }
        let s = &mut *solver;
        let sl = slice::from_raw_parts(gens, s.g);
        if s.inner.update_gens(sl).is_ok() { 0 } else { -1 }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_set_internal_threads(
    solver: *mut FfiOpfSolver,
    n_threads: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() {
            return -1;
        }
        (*solver).inner.set_internal_threads(n_threads);
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_set_soft_tcrp(
    solver: *mut FfiOpfSolver,
    thermal: *const [f64; 3],
    voltage: *const [f64; 3],
    bus_pq: *const [f64; 6],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() {
            return -1;
        }
        let s = &mut *solver;
        let cfg = SoftTcrpConfig {
            thermal: if thermal.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(thermal, s.m).to_vec())
            },
            voltage: if voltage.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(voltage, s.n).to_vec())
            },
            bus_pq: if bus_pq.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(bus_pq, s.n).to_vec())
            },
        };
        if s.inner.set_soft_tcrp(&cfg).is_ok() { 0 } else { -1 }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_set_hvdc(
    solver: *mut FfiOpfSolver,
    n_dc: usize,
    dc_ends: *const [usize; 2],
    dc_params: *const [f64; 12],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() || (n_dc > 0 && (dc_ends.is_null() || dc_params.is_null())) {
            return -1;
        }
        let s = &mut *solver;
        let hvdc: Vec<HvdcSpec> = if n_dc == 0 {
            Vec::new()
        } else {
            let de = slice::from_raw_parts(dc_ends, n_dc);
            let dp = slice::from_raw_parts(dc_params, n_dc);
            (0..n_dc).map(|d| HvdcSpec::from_raw(de[d], dp[d])).collect()
        };
        if s.inner.set_hvdc(&hvdc).is_ok() { 0 } else { -1 }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_solve(
    solver: *mut FfiOpfSolver,
    load: *const [f64; 2],
    bus_io: *mut [f64; 6],
    gen_io: *mut [f64; 4],
    thermal_io: *mut [f64; 2],
    angle_limits_io: *mut [f64; 3],
    hvdc_io: *mut [f64; 6],
    max_steps: usize,
    damping: f64,
    tol: f64,
    push: f64,
    recovery: u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null()
            || load.is_null()
            || bus_io.is_null()
            || gen_io.is_null()
            || thermal_io.is_null()
        {
            return -1;
        }
        let s = &mut *solver;
        let n_dc = s.inner.num_hvdc();
        if n_dc > 0 && hvdc_io.is_null() {
            return -1;
        }
        let load_sl = slice::from_raw_parts(load, s.n);
        let bus_sl = slice::from_raw_parts_mut(bus_io, s.n);
        let gen_sl = slice::from_raw_parts_mut(gen_io, s.g);
        let th_sl = slice::from_raw_parts_mut(thermal_io, s.m);
        let ang_opt = if angle_limits_io.is_null() {
            None
        } else {
            Some(slice::from_raw_parts_mut(angle_limits_io, s.m))
        };
        let hvdc_opt = if n_dc == 0 {
            None
        } else {
            Some(slice::from_raw_parts_mut(hvdc_io, n_dc))
        };
        let opts = OpfOptions {
            max_steps,
            damping,
            tol,
            push,
            recovery: recovery != 0,
        };
        s.inner
            .solve_with_hvdc(load_sl, bus_sl, gen_sl, th_sl, ang_opt, hvdc_opt, &opts)
            .unwrap_or(-1)
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_get_thermal_slacks(
    solver: *const FfiOpfSolver,
    out: *mut [f64; 4],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() || out.is_null() {
            return -1;
        }
        let s = &*solver;
        let v = s.inner.get_thermal_slacks();
        slice::from_raw_parts_mut(out, s.m).copy_from_slice(&v);
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_get_voltage_slacks(
    solver: *const FfiOpfSolver,
    out: *mut [f64; 10],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() || out.is_null() {
            return -1;
        }
        let s = &*solver;
        let v = s.inner.get_voltage_slacks();
        slice::from_raw_parts_mut(out, s.n).copy_from_slice(&v);
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_get_bus_pq_slacks(
    solver: *const FfiOpfSolver,
    out: *mut [f64; 16],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() || out.is_null() {
            return -1;
        }
        let s = &*solver;
        let v = s.inner.get_bus_pq_slacks();
        slice::from_raw_parts_mut(out, s.n).copy_from_slice(&v);
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_opfs_get_hvdc_aux(
    solver: *const FfiOpfSolver,
    out: *mut [f64; 8],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() {
            return -1;
        }
        let s = &*solver;
        let n_dc = s.inner.num_hvdc();
        if n_dc == 0 {
            return 0;
        }
        if out.is_null() {
            return -1;
        }
        let v = s.inner.get_hvdc_aux();
        slice::from_raw_parts_mut(out, n_dc).copy_from_slice(&v);
        0
    }))
    .unwrap_or(-1)
}

// ============================================================================
// 1C. Parallel Multi-Period AC-OPF Batching (`native-grid-core::batch`)
// ============================================================================

/// Opaque wrapper around `native_grid_core::BatchOpfSolver` preserving original HVDC endpoints
/// so per-period HVDC updates only pass `[T * n_dc][12]` parameters.
pub struct FfiBatchOpfSolver {
    inner: CoreBatchOpfSolver,
    base_hvdc_ends_orig: Vec<[usize; 2]>,
}

/// C ABI argument block for `ng_batch_opf_solve`.
/// All arrays are in ORIGINAL (unranked) indexing and period-major contiguous layout.
#[repr(C)]
pub struct NgBatchOpfSolveArgs {
    pub n_periods: usize,
    pub max_steps: usize,
    pub num_threads: usize,
    pub damping: f64,
    pub tol: f64,
    pub push: f64,
    // Required input: [T * n][2]
    pub loads: *const [f64; 2],
    // Optional per-period inputs (NULL => inherit base solver table)
    pub buses: *const [f64; 6],
    pub bus_shunts: *const [f64; 2],
    pub lines: *const [f64; 9],
    pub gens: *const [f64; 7],
    pub hvdc_params: *const [f64; 12],
    // Optional elastic TCRP configs (shared len m/n if *_per_period==0, else T*m / T*n)
    pub soft_thermal: *const [f64; 3],
    pub soft_voltage: *const [f64; 3],
    pub soft_bus_pq: *const [f64; 6],
    // Optional per-period bitmask (bit0=thermal, bit1=voltage, bit2=bus_pq); NULL => apply wherever ptr non-null
    pub soft_period_mask: *const u8,
    // Optional angle limits ([m][3] if angle_per_period==0, else [T * m][3])
    pub angle_limits: *const [f64; 3],
    // Optional warm starts (period-major)
    pub init_bus: *const [f64; 6],
    pub init_gen: *const [f64; 4],
    pub init_thermal: *const [f64; 2],
    pub init_hvdc: *const [f64; 6],
    // Required outputs
    pub out_iters: *mut i32,
    pub out_bus: *mut [f64; 6],
    pub out_gen: *mut [f64; 4],
    pub out_thermal: *mut [f64; 2],
    // Optional outputs (nullable)
    pub out_angle_dual: *mut f64,
    pub out_hvdc: *mut [f64; 6],
    pub out_hvdc_aux: *mut [f64; 8],
    pub out_thermal_slacks: *mut [f64; 4],
    pub out_voltage_slacks: *mut [f64; 10],
    pub out_bus_pq_slacks: *mut [f64; 16],
    // Flags
    pub recovery: u8,
    pub auto_recovery: u8,
    pub soft_thermal_per_period: u8,
    pub soft_voltage_per_period: u8,
    pub soft_bus_pq_per_period: u8,
    pub angle_per_period: u8,
    pub _pad: [u8; 2],
    // Optional final KKT residual output [T] (nullable) and wall-clock deadline (s; <= 0 disables)
    pub out_final_err: *mut f64,
    pub deadline_s: f64,
}

#[no_mangle]
pub unsafe extern "C" fn ng_batch_opf_create(
    n: usize,
    m: usize,
    g: usize,
    n_dc: usize,
    ends: *const [usize; 2],
    buses: *const [f64; 6],
    lines: *const [f64; 9],
    gens: *const [f64; 7],
    dc_ends: *const [usize; 2],
    dc_params: *const [f64; 12],
) -> *mut FfiBatchOpfSolver {
    catch_unwind(AssertUnwindSafe(|| {
        if n <= 1
            || m == 0
            || g == 0
            || ends.is_null()
            || buses.is_null()
            || lines.is_null()
            || gens.is_null()
            || (n_dc > 0 && (dc_ends.is_null() || dc_params.is_null()))
        {
            return std::ptr::null_mut();
        }
        let ends_sl = slice::from_raw_parts(ends, m);
        let buses_sl = slice::from_raw_parts(buses, n);
        let lines_sl = slice::from_raw_parts(lines, m);
        let gens_sl = slice::from_raw_parts(gens, g);
        let mut base_hvdc_ends_orig = Vec::with_capacity(n_dc);
        let mut hvdc_specs = Vec::with_capacity(n_dc);
        if n_dc > 0 {
            let de = slice::from_raw_parts(dc_ends, n_dc);
            let dp = slice::from_raw_parts(dc_params, n_dc);
            for d in 0..n_dc {
                base_hvdc_ends_orig.push(de[d]);
                hvdc_specs.push(HvdcSpec::from_raw(de[d], dp[d]));
            }
        }
        match CoreBatchOpfSolver::new_with_hvdc(ends_sl, buses_sl, lines_sl, gens_sl, &hvdc_specs) {
            Ok(inner) => Box::into_raw(Box::new(FfiBatchOpfSolver {
                inner,
                base_hvdc_ends_orig,
            })),
            Err(_) => std::ptr::null_mut(),
        }
    }))
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn ng_batch_opf_destroy(solver: *mut FfiBatchOpfSolver) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !solver.is_null() {
            drop(Box::from_raw(solver));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn ng_batch_opf_plan_id(solver: *const FfiBatchOpfSolver) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() {
            return 0;
        }
        let sym = (*solver).inner.shared_symbolic_plan();
        Arc::as_ptr(&sym) as usize
    }))
    .unwrap_or(0)
}

/// Solve `T` periods in parallel via Rayon sharing the solver's single `Arc<SymbolicPlan>`.
/// Returns the number of converged periods (`0..=T`), or `-1` on invalid arguments/error.
#[no_mangle]
pub unsafe extern "C" fn ng_batch_opf_solve(
    solver: *const FfiBatchOpfSolver,
    args_ptr: *const NgBatchOpfSolveArgs,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() || args_ptr.is_null() {
            return -1;
        }
        let s = &*solver;
        let a = &*args_ptr;
        let t_len = a.n_periods;
        if t_len == 0 {
            return 0;
        }
        if a.loads.is_null()
            || a.out_iters.is_null()
            || a.out_bus.is_null()
            || a.out_gen.is_null()
            || a.out_thermal.is_null()
        {
            return -1;
        }

        let n = s.inner.num_buses();
        let m = s.inner.num_branches();
        let g = s.inner.num_gens();
        let n_dc = s.inner.num_hvdc();

        let loads = slice::from_raw_parts(a.loads, t_len * n);
        let buses_all = if a.buses.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(a.buses, t_len * n))
        };
        let shunts_all = if a.bus_shunts.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(a.bus_shunts, t_len * n))
        };
        let lines_all = if a.lines.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(a.lines, t_len * m))
        };
        let gens_all = if a.gens.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(a.gens, t_len * g))
        };
        let hvdc_specs_all: Option<Vec<HvdcSpec>> = if a.hvdc_params.is_null() || n_dc == 0 {
            None
        } else {
            let hp = slice::from_raw_parts(a.hvdc_params, t_len * n_dc);
            let mut v = Vec::with_capacity(t_len * n_dc);
            for t in 0..t_len {
                for d in 0..n_dc {
                    v.push(HvdcSpec::from_raw(
                        s.base_hvdc_ends_orig[d],
                        hp[t * n_dc + d],
                    ));
                }
            }
            Some(v)
        };

        let ang_all = if a.angle_limits.is_null() {
            None
        } else if a.angle_per_period != 0 {
            Some(slice::from_raw_parts(a.angle_limits, t_len * m))
        } else {
            Some(slice::from_raw_parts(a.angle_limits, m))
        };

        let init_bus_all = if a.init_bus.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(a.init_bus, t_len * n))
        };
        let init_gen_all = if a.init_gen.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(a.init_gen, t_len * g))
        };
        let init_th_all = if a.init_thermal.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(a.init_thermal, t_len * m))
        };
        let init_dc_all = if a.init_hvdc.is_null() || n_dc == 0 {
            None
        } else {
            Some(slice::from_raw_parts(a.init_hvdc, t_len * n_dc))
        };

        // Build SoftTcrpConfig(s): single shared config when none are per-period and no mask.
        let has_any_soft =
            !a.soft_thermal.is_null() || !a.soft_voltage.is_null() || !a.soft_bus_pq.is_null();
        let any_per_period_soft = !a.soft_period_mask.is_null()
            || (!a.soft_thermal.is_null() && a.soft_thermal_per_period != 0)
            || (!a.soft_voltage.is_null() && a.soft_voltage_per_period != 0)
            || (!a.soft_bus_pq.is_null() && a.soft_bus_pq_per_period != 0);

        let shared_soft: Option<SoftTcrpConfig> = if has_any_soft && !any_per_period_soft {
            Some(SoftTcrpConfig {
                thermal: if a.soft_thermal.is_null() {
                    None
                } else {
                    Some(slice::from_raw_parts(a.soft_thermal, m).to_vec())
                },
                voltage: if a.soft_voltage.is_null() {
                    None
                } else {
                    Some(slice::from_raw_parts(a.soft_voltage, n).to_vec())
                },
                bus_pq: if a.soft_bus_pq.is_null() {
                    None
                } else {
                    Some(slice::from_raw_parts(a.soft_bus_pq, n).to_vec())
                },
            })
        } else {
            None
        };

        let per_period_soft: Vec<Option<SoftTcrpConfig>> = if has_any_soft && any_per_period_soft {
            let mask_sl = if a.soft_period_mask.is_null() {
                None
            } else {
                Some(slice::from_raw_parts(a.soft_period_mask, t_len))
            };
            let th_all = if a.soft_thermal.is_null() {
                None
            } else if a.soft_thermal_per_period != 0 {
                Some(slice::from_raw_parts(a.soft_thermal, t_len * m))
            } else {
                Some(slice::from_raw_parts(a.soft_thermal, m))
            };
            let v_all = if a.soft_voltage.is_null() {
                None
            } else if a.soft_voltage_per_period != 0 {
                Some(slice::from_raw_parts(a.soft_voltage, t_len * n))
            } else {
                Some(slice::from_raw_parts(a.soft_voltage, n))
            };
            let pq_all = if a.soft_bus_pq.is_null() {
                None
            } else if a.soft_bus_pq_per_period != 0 {
                Some(slice::from_raw_parts(a.soft_bus_pq, t_len * n))
            } else {
                Some(slice::from_raw_parts(a.soft_bus_pq, n))
            };

            (0..t_len)
                .map(|t| {
                    let msk = mask_sl.map(|ms| ms[t]).unwrap_or(0x7);
                    let th = if (msk & 1) != 0 {
                        th_all.map(|sl| {
                            if a.soft_thermal_per_period != 0 {
                                sl[t * m..(t + 1) * m].to_vec()
                            } else {
                                sl.to_vec()
                            }
                        })
                    } else {
                        None
                    };
                    let vv = if (msk & 2) != 0 {
                        v_all.map(|sl| {
                            if a.soft_voltage_per_period != 0 {
                                sl[t * n..(t + 1) * n].to_vec()
                            } else {
                                sl.to_vec()
                            }
                        })
                    } else {
                        None
                    };
                    let pq = if (msk & 4) != 0 {
                        pq_all.map(|sl| {
                            if a.soft_bus_pq_per_period != 0 {
                                sl[t * n..(t + 1) * n].to_vec()
                            } else {
                                sl.to_vec()
                            }
                        })
                    } else {
                        None
                    };
                    if th.is_none() && vv.is_none() && pq.is_none() {
                        None
                    } else {
                        Some(SoftTcrpConfig {
                            thermal: th,
                            voltage: vv,
                            bus_pq: pq,
                        })
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut periods: Vec<PeriodInput<'_>> = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let soft_ref = if !per_period_soft.is_empty() {
                per_period_soft[t].as_ref()
            } else {
                shared_soft.as_ref()
            };
            periods.push(PeriodInput {
                load: &loads[t * n..(t + 1) * n],
                buses: buses_all.map(|sl| &sl[t * n..(t + 1) * n]),
                bus_shunts: shunts_all.map(|sl| &sl[t * n..(t + 1) * n]),
                lines: lines_all.map(|sl| &sl[t * m..(t + 1) * m]),
                gens: gens_all.map(|sl| &sl[t * g..(t + 1) * g]),
                hvdc: hvdc_specs_all
                    .as_deref()
                    .map(|sl| &sl[t * n_dc..(t + 1) * n_dc]),
                soft_tcrp: soft_ref,
                angle_limits: ang_all.map(|sl| {
                    if a.angle_per_period != 0 {
                        &sl[t * m..(t + 1) * m]
                    } else {
                        sl
                    }
                }),
                init_bus: init_bus_all.map(|sl| &sl[t * n..(t + 1) * n]),
                init_gen: init_gen_all.map(|sl| &sl[t * g..(t + 1) * g]),
                init_thermal: init_th_all.map(|sl| &sl[t * m..(t + 1) * m]),
                init_hvdc: init_dc_all.map(|sl| &sl[t * n_dc..(t + 1) * n_dc]),
                opts: None,
            });
        }

        let opts = OpfOptions {
            max_steps: a.max_steps,
            damping: a.damping,
            tol: a.tol,
            push: a.push,
            recovery: a.recovery != 0,
        };
        let auto_rec = a.auto_recovery != 0;
        let deadline = if a.deadline_s > 0.0 && a.deadline_s.is_finite() {
            Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(a.deadline_s))
        } else {
            None
        };
        let res = s.inner.solve_batch_with_threads_and_deadline(
            &periods,
            &opts,
            a.num_threads,
            auto_rec,
            deadline,
        );

        let outputs = match res {
            Ok(v) => v,
            Err(_) => return -1,
        };

        let out_iters = slice::from_raw_parts_mut(a.out_iters, t_len);
        let out_bus = slice::from_raw_parts_mut(a.out_bus, t_len * n);
        let out_gen = slice::from_raw_parts_mut(a.out_gen, t_len * g);
        let out_thermal = slice::from_raw_parts_mut(a.out_thermal, t_len * m);
        let mut out_ang = if a.out_angle_dual.is_null() {
            None
        } else {
            Some(slice::from_raw_parts_mut(a.out_angle_dual, t_len * m))
        };
        let mut out_hvdc = if a.out_hvdc.is_null() || n_dc == 0 {
            None
        } else {
            Some(slice::from_raw_parts_mut(a.out_hvdc, t_len * n_dc))
        };
        let mut out_hvdc_aux = if a.out_hvdc_aux.is_null() || n_dc == 0 {
            None
        } else {
            Some(slice::from_raw_parts_mut(a.out_hvdc_aux, t_len * n_dc))
        };
        let mut out_th_sl = if a.out_thermal_slacks.is_null() {
            None
        } else {
            Some(slice::from_raw_parts_mut(a.out_thermal_slacks, t_len * m))
        };
        let mut out_v_sl = if a.out_voltage_slacks.is_null() {
            None
        } else {
            Some(slice::from_raw_parts_mut(a.out_voltage_slacks, t_len * n))
        };
        let mut out_pq_sl = if a.out_bus_pq_slacks.is_null() {
            None
        } else {
            Some(slice::from_raw_parts_mut(a.out_bus_pq_slacks, t_len * n))
        };
        let mut out_ferr = if a.out_final_err.is_null() {
            None
        } else {
            Some(slice::from_raw_parts_mut(a.out_final_err, t_len))
        };

        let mut n_conv = 0i32;
        for (t, po) in outputs.iter().enumerate() {
            out_iters[t] = po.iters;
            if let Some(dst) = out_ferr.as_deref_mut() {
                dst[t] = po.final_err;
            }
            if po.converged {
                n_conv += 1;
            }
            out_bus[t * n..(t + 1) * n].copy_from_slice(&po.bus);
            out_gen[t * g..(t + 1) * g].copy_from_slice(&po.gen);
            out_thermal[t * m..(t + 1) * m].copy_from_slice(&po.thermal);
            if let Some(dst) = out_ang.as_deref_mut() {
                if po.angle_dual.len() == m {
                    dst[t * m..(t + 1) * m].copy_from_slice(&po.angle_dual);
                } else {
                    dst[t * m..(t + 1) * m].fill(0.0);
                }
            }
            if let Some(dst) = out_hvdc.as_deref_mut() {
                if po.hvdc.len() == n_dc {
                    dst[t * n_dc..(t + 1) * n_dc].copy_from_slice(&po.hvdc);
                }
            }
            if let Some(dst) = out_hvdc_aux.as_deref_mut() {
                if po.hvdc_aux.len() == n_dc {
                    dst[t * n_dc..(t + 1) * n_dc].copy_from_slice(&po.hvdc_aux);
                }
            }
            if let Some(dst) = out_th_sl.as_deref_mut() {
                if po.thermal_slacks.len() == m {
                    dst[t * m..(t + 1) * m].copy_from_slice(&po.thermal_slacks);
                } else {
                    dst[t * m..(t + 1) * m].fill([0.0; 4]);
                }
            }
            if let Some(dst) = out_v_sl.as_deref_mut() {
                if po.voltage_slacks.len() == n {
                    dst[t * n..(t + 1) * n].copy_from_slice(&po.voltage_slacks);
                } else {
                    dst[t * n..(t + 1) * n].fill([0.0; 10]);
                }
            }
            if let Some(dst) = out_pq_sl.as_deref_mut() {
                if po.bus_pq_slacks.len() == n {
                    dst[t * n..(t + 1) * n].copy_from_slice(&po.bus_pq_slacks);
                } else {
                    dst[t * n..(t + 1) * n].fill([0.0; 16]);
                }
            }
        }
        n_conv
    }))
    .unwrap_or(-1)
}

// ============================================================================
// 2. Zero-Rebuild Batched SIMD N-1 Engine (`native-grid-scopf::batch_n1`)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn ng_batch_create(
    n: usize,
    m: usize,
    g: usize,
    ends_in: *const [usize; 2],
    buses_in: *const [f64; 6],
    lines_in: *const [f64; 9],
    gen_in: *const [f64; 7],
    bounds_in: *const [f64; 2],
    log_tap_in: *const f64,
    shift_rad_in: *const f64,
    slack_ranked: usize,
    shifted: u8,
) -> *mut SharedModel {
    batch_create(
        n,
        m,
        g,
        ends_in,
        buses_in,
        lines_in,
        gen_in,
        bounds_in,
        log_tap_in,
        shift_rad_in,
        slack_ranked,
        shifted,
    )
}

#[no_mangle]
pub unsafe extern "C" fn ng_batch_destroy(model: *mut SharedModel) {
    batch_destroy(model);
}

#[no_mangle]
pub unsafe extern "C" fn ng_batch_stats(
    model: *const SharedModel,
    out_total_blocks: *mut usize,
    out_n_supernodes: *mut usize,
    out_max_deg: *mut usize,
    out_max_sn_w: *mut usize,
) {
    batch_stats(
        model,
        out_total_blocks,
        out_n_supernodes,
        out_max_deg,
        out_max_sn_w,
    );
}

#[no_mangle]
pub unsafe extern "C" fn ng_batch_exec_create(
    model: *const SharedModel,
    n_threads: usize,
    alloc_simd4: u8,
    alloc_simd8: u8,
) -> *mut BatchExecutor {
    batch_exec_create(model, n_threads, alloc_simd4, alloc_simd8)
}

#[no_mangle]
pub unsafe extern "C" fn ng_batch_exec_destroy(exec: *mut BatchExecutor) {
    batch_exec_destroy(exec);
}

#[no_mangle]
pub unsafe extern "C" fn ng_batch_solve_base(
    model: *const SharedModel,
    exec: *mut BatchExecutor,
    load_in: *const [f64; 2],
    out_bus: *mut [f64; 6],
    out_gen: *mut V,
    out_th: *mut [f64; 2],
    out_ang: *mut f64,
    out_iters: *mut i32,
    out_kkt: *mut f64,
) -> i32 {
    batch_solve_base(
        model, exec, load_in, out_bus, out_gen, out_th, out_ang, out_iters, out_kkt,
    )
}

#[no_mangle]
pub unsafe extern "C" fn ng_batch_solve_n1(
    model: *const SharedModel,
    exec: *mut BatchExecutor,
    load_in: *const [f64; 2],
    anchor_bus_in: *const [f64; 6],
    anchor_gen_in: *const V,
    anchor_th_in: *const [f64; 2],
    anchor_ang_in: *const f64,
    cuts_in: *const usize,
    k_cont: usize,
    n_threads: usize,
    mode: u32,
    out_ok: *mut u8,
    out_method: *mut u8,
    out_iters: *mut i32,
    out_kkt: *mut f64,
    out_bus: *mut [f64; 6],
    out_gen: *mut V,
    out_th: *mut [f64; 2],
    out_ang: *mut f64,
) -> i32 {
    batch_solve_n1(
        model,
        exec,
        load_in,
        anchor_bus_in,
        anchor_gen_in,
        anchor_th_in,
        anchor_ang_in,
        cuts_in,
        k_cont,
        n_threads,
        mode,
        out_ok,
        out_method,
        out_iters,
        out_kkt,
        out_bus,
        out_gen,
        out_th,
        out_ang,
    )
}

// ============================================================================
// 2B. Parallel Sparse DC-LODF Contingency Screener (`native-grid-scopf::lodf`)
// ============================================================================

#[inline]
fn ctg_status_to_u8(st: ContingencyStatus) -> u8 {
    match st {
        ContingencyStatus::Active => 0,
        ContingencyStatus::Islanding => 1,
        ContingencyStatus::Offline => 2,
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NgLodfViolation {
    pub period: usize,
    pub contingency_idx: usize,
    pub out_branch: usize,
    pub monitored_branch_idx: usize,
    pub lodf_val: f64,
    pub overload: f64,
    pub p_post: f64,
    pub s_post: f64,
    pub s_eff_ctg: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NgLodfScreenSummary {
    pub n_islanding: usize,
    pub n_violations: usize,
    pub global_max_overload: f64,
    pub total_worst_penalty: f64,
    pub total_avg_penalty: f64,
    pub total_c3_penalty: f64,
}

#[repr(C)]
pub struct NgLodfScreenArgs {
    pub contingencies: *const usize,
    pub n_contingencies: usize,
    pub n_periods: usize,
    pub f_base: *const f64,
    pub q_base: *const f64,
    pub s_max_ctg: *const f64,
    pub c_s: f64,
    pub dt: *const f64,
    pub top_m: usize,
    pub cut_tol: f64,
    pub min_cut_lodf: f64,
    pub num_threads: usize,
    // Outputs (arrays nullable when not requested; out_summary required)
    pub out_ctg_status: *mut u8,
    pub out_max_overload: *mut f64,
    pub out_sum_overload: *mut f64,
    pub out_penalty_cost: *mut f64,
    pub out_period_worst_penalty: *mut f64,
    pub out_period_avg_penalty: *mut f64,
    pub out_violations: *mut NgLodfViolation,
    pub out_summary: *mut NgLodfScreenSummary,
}

unsafe fn write_screen_report(rep: &ScreenReport, a: &NgLodfScreenArgs) {
    let t_len = rep.n_periods;
    let k_len = rep.n_contingencies;
    if !a.out_ctg_status.is_null() && k_len > 0 {
        let dst = slice::from_raw_parts_mut(a.out_ctg_status, k_len);
        for k in 0..k_len {
            dst[k] = ctg_status_to_u8(rep.ctg_status[k]);
        }
    }
    let tk = t_len * k_len;
    if tk > 0 {
        if !a.out_max_overload.is_null() {
            slice::from_raw_parts_mut(a.out_max_overload, tk).copy_from_slice(&rep.max_overload);
        }
        if !a.out_sum_overload.is_null() {
            slice::from_raw_parts_mut(a.out_sum_overload, tk).copy_from_slice(&rep.sum_overload);
        }
        if !a.out_penalty_cost.is_null() {
            slice::from_raw_parts_mut(a.out_penalty_cost, tk).copy_from_slice(&rep.penalty_cost);
        }
    }
    if t_len > 0 {
        if !a.out_period_worst_penalty.is_null() {
            slice::from_raw_parts_mut(a.out_period_worst_penalty, t_len)
                .copy_from_slice(&rep.period_worst_penalty);
        }
        if !a.out_period_avg_penalty.is_null() {
            slice::from_raw_parts_mut(a.out_period_avg_penalty, t_len)
                .copy_from_slice(&rep.period_avg_penalty);
        }
    }
    let n_write = rep.top_violations.len().min(a.top_m);
    if !a.out_violations.is_null() && n_write > 0 {
        let dst = slice::from_raw_parts_mut(a.out_violations, n_write);
        for (i, v) in rep.top_violations.iter().take(n_write).enumerate() {
            dst[i] = NgLodfViolation {
                period: v.period,
                contingency_idx: v.contingency_idx,
                out_branch: v.out_branch,
                monitored_branch_idx: v.monitored_branch_idx,
                lodf_val: v.lodf_val,
                overload: v.overload,
                p_post: v.p_post,
                s_post: v.s_post,
                s_eff_ctg: v.s_eff_ctg,
            };
        }
    }
    if !a.out_summary.is_null() {
        *a.out_summary = NgLodfScreenSummary {
            n_islanding: rep.n_islanding,
            n_violations: n_write,
            global_max_overload: rep.global_max_overload,
            total_worst_penalty: rep.total_worst_penalty,
            total_avg_penalty: rep.total_avg_penalty,
            total_c3_penalty: rep.total_c3_penalty,
        };
    }
}

#[no_mangle]
pub unsafe extern "C" fn ng_lodf_create(
    n_buses: usize,
    n_branches: usize,
    ends: *const [usize; 2],
    branch_b: *const f64,
    branch_active: *const u8,
    has_ref_bus: u8,
    ref_bus: usize,
    from_series_b_sr: u8,
    island_tol: f64,
) -> *mut DcLodfScreener {
    catch_unwind(AssertUnwindSafe(|| {
        if n_buses == 0 || (n_branches > 0 && (ends.is_null() || branch_b.is_null())) {
            return std::ptr::null_mut();
        }
        let ends_sl = if n_branches == 0 {
            &[]
        } else {
            slice::from_raw_parts(ends, n_branches)
        };
        let b_sl = if n_branches == 0 {
            &[]
        } else {
            slice::from_raw_parts(branch_b, n_branches)
        };
        let act_vec: Option<Vec<bool>> = if branch_active.is_null() {
            None
        } else {
            Some(
                slice::from_raw_parts(branch_active, n_branches)
                    .iter()
                    .map(|&v| v != 0)
                    .collect(),
            )
        };
        let rb = if has_ref_bus != 0 { Some(ref_bus) } else { None };
        let res = if from_series_b_sr != 0 {
            DcLodfScreener::from_series_b_sr(n_buses, ends_sl, b_sl, act_vec.as_deref(), rb)
        } else {
            DcLodfScreener::new(n_buses, ends_sl, b_sl, act_vec.as_deref(), rb)
        };
        match res {
            Ok(scr) => {
                let scr = if island_tol.is_finite() && island_tol >= 0.0 {
                    scr.with_island_tol(island_tol)
                } else {
                    scr
                };
                Box::into_raw(Box::new(scr))
            }
            Err(_) => std::ptr::null_mut(),
        }
    }))
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn ng_lodf_destroy(ptr: *mut DcLodfScreener) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            drop(Box::from_raw(ptr));
        }
    }));
}

/// Writes `[n_buses, n_branches, n_components, factor_nnz]` into `out_stats` (len 4).
#[no_mangle]
pub unsafe extern "C" fn ng_lodf_stats(
    ptr: *const DcLodfScreener,
    out_stats: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() || out_stats.is_null() {
            return -1;
        }
        let s = &*ptr;
        let out = slice::from_raw_parts_mut(out_stats, 4);
        out[0] = s.n_buses();
        out[1] = s.n_branches();
        out[2] = s.n_components();
        out[3] = s.factor_nnz();
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_lodf_is_bridge_all(
    ptr: *const DcLodfScreener,
    out_bridges: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() {
            return -1;
        }
        let s = &*ptr;
        let m = s.n_branches();
        if m == 0 {
            return 0;
        }
        if out_bridges.is_null() {
            return -1;
        }
        let out = slice::from_raw_parts_mut(out_bridges, m);
        for e in 0..m {
            out[e] = u8::from(s.is_bridge(e));
        }
        0
    }))
    .unwrap_or(-1)
}

/// Write branch status, transfer reactance, leverage and the outage
/// denominator. Each output has one entry per original branch.
#[no_mangle]
pub unsafe extern "C" fn ng_lodf_leverage(
    ptr: *const DcLodfScreener,
    count: usize,
    by_solve: u8,
    status: *mut u8,
    x_kk: *mut f64,
    leverage: *mut f64,
    denom: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(grid) = ptr.as_ref() else { return -1 };
        if count != grid.n_branches() || by_solve > 1 { return -1; }
        if count == 0 { return 0; }
        if status.is_null() || [x_kk, leverage, denom].iter().any(|p| p.is_null() || !p.is_aligned()) {
            return -1;
        }
        let map = if by_solve == 1 { grid.leverage_by_solve() } else { grid.all_branch_leverage() };
        let Ok(map) = map else { return -2 };
        for (i, entry) in map.iter().enumerate() {
            status.add(i).write(ctg_status_to_u8(entry.status));
            x_kk.add(i).write(entry.x_kk);
            leverage.add(i).write(entry.leverage);
            denom.add(i).write(entry.denominator);
        }
        0
    })).unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_lodf_solve_dc_flows(
    ptr: *const DcLodfScreener,
    bus_p_inj: *const f64,
    branch_phi: *const f64,
    out_theta: *mut f64,
    out_flows: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() || bus_p_inj.is_null() || out_theta.is_null() {
            return -1;
        }
        let s = &*ptr;
        let n = s.n_buses();
        let m = s.n_branches();
        if m > 0 && out_flows.is_null() {
            return -1;
        }
        let pinj = slice::from_raw_parts(bus_p_inj, n);
        let phi = if branch_phi.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(branch_phi, m))
        };
        match s.solve_dc_flows(pinj, phi) {
            Ok((theta, flows)) => {
                slice::from_raw_parts_mut(out_theta, n).copy_from_slice(&theta);
                if m > 0 {
                    slice::from_raw_parts_mut(out_flows, m).copy_from_slice(&flows);
                }
                0
            }
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_lodf_ptdf_transfer(
    ptr: *const DcLodfScreener,
    from_bus: usize,
    to_bus: usize,
    out_ptdf: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() {
            return -1;
        }
        let s = &*ptr;
        let m = s.n_branches();
        if m > 0 && out_ptdf.is_null() {
            return -1;
        }
        match s.compute_ptdf_transfer(from_bus, to_bus) {
            Ok(v) => {
                if m > 0 {
                    slice::from_raw_parts_mut(out_ptdf, m).copy_from_slice(&v);
                }
                0
            }
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_lodf_column(
    ptr: *const DcLodfScreener,
    out_branch: usize,
    out_status: *mut u8,
    out_x_kk: *mut f64,
    out_denom: *mut f64,
    out_values: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() {
            return -1;
        }
        let s = &*ptr;
        let m = s.n_branches();
        if m > 0 && out_values.is_null() {
            return -1;
        }
        match s.compute_lodf_column(out_branch) {
            Ok(col) => {
                if !out_status.is_null() {
                    *out_status = ctg_status_to_u8(col.status);
                }
                if !out_x_kk.is_null() {
                    *out_x_kk = col.x_kk;
                }
                if !out_denom.is_null() {
                    *out_denom = col.denom;
                }
                if m > 0 {
                    slice::from_raw_parts_mut(out_values, m).copy_from_slice(&col.values);
                }
                0
            }
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_lodf_screen_multi_period(
    ptr: *const DcLodfScreener,
    args_ptr: *const NgLodfScreenArgs,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() || args_ptr.is_null() {
            return -1;
        }
        let s = &*ptr;
        let a = &*args_ptr;
        let m = s.n_branches();
        let k_len = a.n_contingencies;
        let t_len = a.n_periods;
        if (k_len > 0 && a.contingencies.is_null())
            || (m > 0 && t_len > 0 && a.f_base.is_null())
            || (m > 0 && a.s_max_ctg.is_null())
            || (t_len > 0 && a.dt.is_null())
            || a.out_summary.is_null()
        {
            return -1;
        }
        let ctgs = if k_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(a.contingencies, k_len)
        };
        let f_base = if m * t_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(a.f_base, m * t_len)
        };
        let q_base = if a.q_base.is_null() {
            None
        } else if m * t_len == 0 {
            Some(&[][..])
        } else {
            Some(slice::from_raw_parts(a.q_base, m * t_len))
        };
        let s_max = if m == 0 {
            &[]
        } else {
            slice::from_raw_parts(a.s_max_ctg, m)
        };
        let dt = if t_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(a.dt, t_len)
        };
        let cfg = ScreenConfig {
            top_m: a.top_m,
            cut_tol: a.cut_tol,
            min_cut_lodf: a.min_cut_lodf,
            num_threads: a.num_threads,
        };
        match s.screen_multi_period(ctgs, t_len, f_base, q_base, s_max, a.c_s, dt, &cfg) {
            Ok(rep) => {
                write_screen_report(&rep, a);
                0
            }
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_lodf_build_sparse(
    ptr: *const DcLodfScreener,
    contingencies: *const usize,
    n_ctg: usize,
    lodf_drop_tol: f64,
    num_threads: usize,
) -> *mut SparseLodfMatrix {
    catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() || (n_ctg > 0 && contingencies.is_null()) {
            return std::ptr::null_mut();
        }
        let s = &*ptr;
        let ctgs = if n_ctg == 0 {
            &[]
        } else {
            slice::from_raw_parts(contingencies, n_ctg)
        };
        match s.build_sparse_lodf(ctgs, lodf_drop_tol, num_threads) {
            Ok(mat) => Box::into_raw(Box::new(mat)),
            Err(_) => std::ptr::null_mut(),
        }
    }))
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn ng_sparse_lodf_destroy(ptr: *mut SparseLodfMatrix) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            drop(Box::from_raw(ptr));
        }
    }));
}

/// Writes `[n_branches, n_contingencies, nnz]` into `out_stats` (len 3).
#[no_mangle]
pub unsafe extern "C" fn ng_sparse_lodf_stats(
    ptr: *const SparseLodfMatrix,
    out_stats: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() || out_stats.is_null() {
            return -1;
        }
        let mat = &*ptr;
        let out = slice::from_raw_parts_mut(out_stats, 3);
        out[0] = mat.n_branches();
        out[1] = mat.n_contingencies();
        out[2] = mat.nnz();
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_sparse_lodf_screen_multi_period(
    ptr: *const SparseLodfMatrix,
    args_ptr: *const NgLodfScreenArgs,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() || args_ptr.is_null() {
            return -1;
        }
        let mat = &*ptr;
        let a = &*args_ptr;
        let m = mat.n_branches();
        let t_len = a.n_periods;
        if (m > 0 && t_len > 0 && a.f_base.is_null())
            || (m > 0 && a.s_max_ctg.is_null())
            || (t_len > 0 && a.dt.is_null())
            || a.out_summary.is_null()
        {
            return -1;
        }
        let f_base = if m * t_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(a.f_base, m * t_len)
        };
        let q_base = if a.q_base.is_null() {
            None
        } else if m * t_len == 0 {
            Some(&[][..])
        } else {
            Some(slice::from_raw_parts(a.q_base, m * t_len))
        };
        let s_max = if m == 0 {
            &[]
        } else {
            slice::from_raw_parts(a.s_max_ctg, m)
        };
        let dt = if t_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(a.dt, t_len)
        };
        let cfg = ScreenConfig {
            top_m: a.top_m,
            cut_tol: a.cut_tol,
            min_cut_lodf: a.min_cut_lodf,
            num_threads: a.num_threads,
        };
        match mat.screen_multi_period(t_len, f_base, q_base, s_max, a.c_s, dt, &cfg) {
            Ok(rep) => {
                write_screen_report(&rep, a);
                0
            }
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

// ============================================================================
// 3. Coupled Block-Arrowhead Schur AC-SCOPF (`native-grid-scopf::arrowhead`)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn ng_arrowhead_create(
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
    outage_edge_ptr: *const i64,
    emerg_mult: f64,
    nc: usize,
    cpl_gens_ptr: *const usize,
    cpl_deltas_ptr: *const f64,
    n_threads: usize,
) -> *mut ArrowheadScopf {
    catch_unwind(AssertUnwindSafe(|| {
        if nb == 0
            || ne == 0
            || ng == 0
            || ends_ptr.is_null()
            || buses_ptr.is_null()
            || lines_ptr.is_null()
            || ang_bounds_ptr.is_null()
            || gens_ptr.is_null()
            || load_ptr.is_null()
            || (k_cont > 0 && outage_edge_ptr.is_null())
            || (nc > 0 && (cpl_gens_ptr.is_null() || cpl_deltas_ptr.is_null()))
        {
            return std::ptr::null_mut();
        }
        create_arrowhead_scopf(
            nb,
            ne,
            ng,
            k_cont,
            ends_ptr,
            buses_ptr,
            lines_ptr,
            ang_bounds_ptr,
            gens_ptr,
            load_ptr,
            outage_edge_ptr,
            emerg_mult,
            nc,
            cpl_gens_ptr,
            cpl_deltas_ptr,
            n_threads,
        )
    }))
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn ng_arrowhead_destroy(ptr: *mut ArrowheadScopf) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        destroy_arrowhead_scopf(ptr);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn ng_arrowhead_solve(
    ptr: *mut ArrowheadScopf,
    max_iter: usize,
    tol: f64,
    bus_out: *mut [f64; 6],
    gen_out: *mut [f64; 4],
    thermal_out: *mut [f64; 2],
    angle_out: *mut f64,
    ramp_out: *mut f64,
    timing_out: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null()
            || bus_out.is_null()
            || gen_out.is_null()
            || thermal_out.is_null()
            || angle_out.is_null()
            || timing_out.is_null()
        {
            return -1;
        }
        solve_arrowhead_scopf(
            ptr, max_iter, tol, bus_out, gen_out, thermal_out, angle_out, ramp_out, timing_out,
        )
    }))
    .unwrap_or(-1)
}

// ============================================================================
// 4. Multi-Period Block-Tridiagonal AC-OPF + BESS (`native-grid-mp`)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn ng_mp_order(
    n: usize,
    m: usize,
    edges: *const [usize; 2],
    out: *mut usize,
) {
    mp_order(n, m, edges, out);
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_create(
    t_len: usize,
    dt: f64,
    n: usize,
    m: usize,
    g: usize,
    ns: usize,
    ends_in: *const [usize; 2],
    buses: *const [f64; 6],
    lines_in: *const [f64; 9],
    gen_in: *const [f64; 8],
    bess_in: *const [f64; 11],
) -> *mut MpGrid {
    mp_create(
        t_len, dt, n, m, g, ns, ends_in, buses, lines_in, gen_in, bess_in,
    )
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_destroy(grid: *mut MpGrid) {
    mp_destroy(grid);
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_transformer_start(
    grid: *const MpGrid,
    log_tap: *const f64,
    shift_rad: *const f64,
    slack_ranked: usize,
    vm_out: *mut f64,
    va_out: *mut f64,
) -> i32 {
    mp_transformer_start(grid, log_tap, shift_rad, slack_ranked, vm_out, va_out)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_solve_anchor(
    grid: *mut MpGrid,
    t_anchor: usize,
    load: *const [f64; 2],
    bus: *mut [f64; 6],
    gen: *mut V,
    thermal: *mut [f64; 2],
    angle_limits: *mut [f64; 3],
    tol_anchor: f64,
    steps: usize,
) -> i32 {
    mp_solve_anchor(
        grid,
        t_anchor,
        load,
        bus,
        gen,
        thermal,
        angle_limits,
        tol_anchor,
        steps,
    )
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_warmstart_decoupled(
    grid: *mut MpGrid,
    load: *const [f64; 2],
    bus: *mut [f64; 6],
    gen: *mut V,
    thermal: *mut [f64; 2],
    angle_limits: *mut [f64; 3],
    tol_pre: f64,
    steps: usize,
) -> i32 {
    mp_warmstart_decoupled(
        grid,
        load,
        bus,
        gen,
        thermal,
        angle_limits,
        tol_pre,
        steps,
    )
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_solve(
    grid: *mut MpGrid,
    load: *const [f64; 2],
    bus: *mut [f64; 6],
    gen: *mut V,
    thermal: *mut [f64; 2],
    angle_limits: *mut [f64; 3],
    bess_state: *mut [f64; 7],
    nu_ramp: *mut f64,
    steps: usize,
    damping: f64,
    tol: f64,
    push: f64,
    trace: *mut f64,
    recovery: u8,
) -> i32 {
    mp_solve(
        grid,
        load,
        bus,
        gen,
        thermal,
        angle_limits,
        bess_state,
        nu_ramp,
        steps,
        damping,
        tol,
        push,
        trace,
        recovery,
    )
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_set_deadline_s(grid: *mut MpGrid, deadline_s: f64) -> i32 {
    mp_set_deadline_s(grid, deadline_s)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_num_ramps(grid: *const MpGrid) -> usize {
    mp_num_ramps(grid)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_set_dt_periods(grid: *mut MpGrid, dt_t: *const f64) -> i32 {
    mp_set_dt_periods(grid, dt_t)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_set_gen_period_bounds(
    grid: *mut MpGrid,
    bounds: *const [f64; 6],
) -> i32 {
    mp_set_gen_period_bounds(grid, bounds)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_set_ramp_asymmetric(
    grid: *mut MpGrid,
    ramps: *const [f64; 2],
) -> i32 {
    mp_set_ramp_asymmetric(grid, ramps)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_set_bus_period_shunts(
    grid: *mut MpGrid,
    shunts: *const [f64; 2],
) -> i32 {
    mp_set_bus_period_shunts(grid, shunts)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_set_lines_period(
    grid: *mut MpGrid,
    lines_t: *const [f64; 9],
) -> i32 {
    mp_set_lines_period(grid, lines_t)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_set_bus_pq_soft(
    grid: *mut MpGrid,
    cfg: *const [f64; 6],
) -> i32 {
    mp_set_bus_pq_soft(grid, cfg)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_get_bus_pq_slacks(
    grid: *const MpGrid,
    out: *mut [f64; 16],
) -> i32 {
    mp_get_bus_pq_slacks(grid, out)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_set_thermal_soft(
    grid: *mut MpGrid,
    cfg: *const [f64; 3],
) -> i32 {
    mp_set_thermal_soft(grid, cfg)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_get_thermal_slacks(
    grid: *const MpGrid,
    out: *mut [f64; 4],
) -> i32 {
    mp_get_thermal_slacks(grid, out)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_set_hvdc(
    grid: *mut MpGrid,
    n_dc: usize,
    dc_ends: *const [usize; 2],
    dc_params: *const [f64; 12],
) -> i32 {
    mp_set_hvdc(grid, n_dc, dc_ends, dc_params)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_set_hvdc_state(
    grid: *mut MpGrid,
    state: *const [f64; 6],
) -> i32 {
    mp_set_hvdc_state(grid, state)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_get_hvdc_state(
    grid: *const MpGrid,
    out: *mut [f64; 6],
) -> i32 {
    mp_get_hvdc_state(grid, out)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_set_energy_windows(
    grid: *mut MpGrid,
    n_win: usize,
    win_meta: *const [usize; 3],
    win_spec: *const [f64; 4],
) -> i32 {
    mp_set_energy_windows(grid, n_win, win_meta, win_spec)
}

#[no_mangle]
pub unsafe extern "C" fn ng_mp_get_energy_window_state(
    grid: *const MpGrid,
    out: *mut [f64; 4],
) -> i32 {
    mp_get_energy_window_state(grid, out)
}

// ============================================================================
// 5. AC-OTS Dual Sensitivity, SC-OTS Topology & Discrete Controls (`native-grid-ots`)
// ============================================================================

/// Compute O(|E|) exact first-order AC KKT switching sensitivity.
/// Writes `[m][7]` rows into `out_sens`: `[g_p, g_q, g_pq, g_therm, g_ang, g_adm, g_full]`.
#[no_mangle]
pub unsafe extern "C" fn ng_ots_first_order_sensitivity(
    n: usize,
    m: usize,
    ends: *const [usize; 2],
    lines: *const [f64; 9],
    bus_sol: *const [f64; 6],
    thermal_sol: *const [f64; 2],
    angle_dual: *const f64,
    cost_scale: f64,
    out_sens: *mut [f64; 7],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0
            || m == 0
            || ends.is_null()
            || lines.is_null()
            || bus_sol.is_null()
            || thermal_sol.is_null()
            || angle_dual.is_null()
            || out_sens.is_null()
            || !(cost_scale > 0.0 && cost_scale.is_finite())
        {
            return -1;
        }
        let s = compute_first_order_sensitivity(
            slice::from_raw_parts(ends, m),
            slice::from_raw_parts(lines, m),
            slice::from_raw_parts(bus_sol, n),
            slice::from_raw_parts(thermal_sol, m),
            slice::from_raw_parts(angle_dual, m),
            cost_scale,
        );
        let out = slice::from_raw_parts_mut(out_sens, m);
        for e in 0..m {
            out[e] = [
                s.g_p[e],
                s.g_q[e],
                s.g_pq[e],
                s.g_therm[e],
                s.g_ang[e],
                s.g_adm[e],
                s.g_full[e],
            ];
        }
        0
    }))
    .unwrap_or(-1)
}

/// Check SC-OTS topology security when opening `k_open` branches listed in `open_edges`.
/// Writes `[connected(0/1), num_components, opened_bridge(0/1), n_new_bridges, two_edge_preserved(0/1)]`
/// into `out_summary` (length 5).
#[no_mangle]
pub unsafe extern "C" fn ng_ots_check_scots_topology(
    n: usize,
    m: usize,
    ends: *const [usize; 2],
    open_edges: *const usize,
    k_open: usize,
    out_summary: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0 || m == 0 || ends.is_null() || out_summary.is_null() || (k_open > 0 && open_edges.is_null()) {
            return -1;
        }
        let ends_sl = slice::from_raw_parts(ends, m);
        let open_sl = if k_open == 0 {
            &[]
        } else {
            slice::from_raw_parts(open_edges, k_open)
        };
        let rep = check_scots_topology(n, ends_sl, open_sl);
        let out = slice::from_raw_parts_mut(out_summary, 5);
        out[0] = usize::from(rep.connected);
        out[1] = rep.num_components;
        out[2] = usize::from(rep.opened_a_bridge);
        out[3] = rep.new_bridges.len();
        out[4] = usize::from(rep.two_edge_preserved);
        0
    }))
    .unwrap_or(-1)
}

/// Compute exact O(|V| + |E|) Envelope Theorem sensitivities for discrete controls:
/// `out_dj_dtap` (`[m]`), `out_dj_dphi` (`[m]`), `out_dj_dbs` (`[n]`).
#[no_mangle]
pub unsafe extern "C" fn ng_discrete_sensitivities(
    n: usize,
    m: usize,
    ends: *const [usize; 2],
    lines: *const [f64; 9],
    tap_ratio: *const f64,
    bus_sol: *const [f64; 6],
    thermal_sol: *const [f64; 2],
    cost_scale: f64,
    out_dj_dtap: *mut f64,
    out_dj_dphi: *mut f64,
    out_dj_dbs: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0
            || m == 0
            || ends.is_null()
            || lines.is_null()
            || tap_ratio.is_null()
            || bus_sol.is_null()
            || thermal_sol.is_null()
            || out_dj_dtap.is_null()
            || out_dj_dphi.is_null()
            || out_dj_dbs.is_null()
            || !(cost_scale > 0.0 && cost_scale.is_finite())
        {
            return -1;
        }
        let s = compute_discrete_sensitivities(
            slice::from_raw_parts(ends, m),
            slice::from_raw_parts(lines, m),
            slice::from_raw_parts(tap_ratio, m),
            slice::from_raw_parts(bus_sol, n),
            slice::from_raw_parts(thermal_sol, m),
            cost_scale,
        );
        slice::from_raw_parts_mut(out_dj_dtap, m).copy_from_slice(&s.dj_dtap);
        slice::from_raw_parts_mut(out_dj_dphi, m).copy_from_slice(&s.dj_dphi);
        slice::from_raw_parts_mut(out_dj_dbs, n).copy_from_slice(&s.dj_dbs);
        0
    }))
    .unwrap_or(-1)
}

/// Extended O(|V| + |E|) Envelope Theorem sensitivities including bus shunt conductance `dj_dgs`:
/// all four output pointers (`out_dj_dtap`, `out_dj_dphi`, `out_dj_dbs`, `out_dj_dgs`) are nullable.
#[no_mangle]
pub unsafe extern "C" fn ng_discrete_sensitivities_ex(
    n: usize,
    m: usize,
    ends: *const [usize; 2],
    lines: *const [f64; 9],
    tap_ratio: *const f64,
    bus_sol: *const [f64; 6],
    thermal_sol: *const [f64; 2],
    cost_scale: f64,
    out_dj_dtap: *mut f64,
    out_dj_dphi: *mut f64,
    out_dj_dbs: *mut f64,
    out_dj_dgs: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0
            || m == 0
            || ends.is_null()
            || lines.is_null()
            || tap_ratio.is_null()
            || bus_sol.is_null()
            || thermal_sol.is_null()
            || !(cost_scale > 0.0 && cost_scale.is_finite())
        {
            return -1;
        }
        let s = compute_discrete_sensitivities_ex(
            slice::from_raw_parts(ends, m),
            slice::from_raw_parts(lines, m),
            slice::from_raw_parts(tap_ratio, m),
            slice::from_raw_parts(bus_sol, n),
            slice::from_raw_parts(thermal_sol, m),
            cost_scale,
        );
        if !out_dj_dtap.is_null() {
            slice::from_raw_parts_mut(out_dj_dtap, m).copy_from_slice(&s.dj_dtap);
        }
        if !out_dj_dphi.is_null() {
            slice::from_raw_parts_mut(out_dj_dphi, m).copy_from_slice(&s.dj_dphi);
        }
        if !out_dj_dbs.is_null() {
            slice::from_raw_parts_mut(out_dj_dbs, n).copy_from_slice(&s.dj_dbs);
        }
        if !out_dj_dgs.is_null() {
            slice::from_raw_parts_mut(out_dj_dgs, n).copy_from_slice(&s.dj_dgs);
        }
        0
    }))
    .unwrap_or(-1)
}

/// Recompute branch 2x2 admittance `[m][9]` for ARPA-E C3 asymmetric pi branches
/// `(g_sr, b_sr, b_ch, g_fr, b_fr, g_to, b_to, tap, shift_rad, rate_sq)`.
#[no_mangle]
pub unsafe extern "C" fn ng_discrete_recompute_admittance_c3(
    m: usize,
    g_sr: *const f64,
    b_sr: *const f64,
    b_ch: *const f64,
    g_fr: *const f64,
    b_fr: *const f64,
    g_to: *const f64,
    b_to: *const f64,
    tap: *const f64,
    shift_rad: *const f64,
    rate_sq: *const f64,
    out_lines: *mut [f64; 9],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if m == 0 {
            return 0;
        }
        if g_sr.is_null()
            || b_sr.is_null()
            || b_ch.is_null()
            || g_fr.is_null()
            || b_fr.is_null()
            || g_to.is_null()
            || b_to.is_null()
            || tap.is_null()
            || shift_rad.is_null()
            || rate_sq.is_null()
            || out_lines.is_null()
        {
            return -1;
        }
        let gsr_s = slice::from_raw_parts(g_sr, m);
        let bsr_s = slice::from_raw_parts(b_sr, m);
        let bch_s = slice::from_raw_parts(b_ch, m);
        let gfr_s = slice::from_raw_parts(g_fr, m);
        let bfr_s = slice::from_raw_parts(b_fr, m);
        let gto_s = slice::from_raw_parts(g_to, m);
        let bto_s = slice::from_raw_parts(b_to, m);
        let t_s = slice::from_raw_parts(tap, m);
        let sh_s = slice::from_raw_parts(shift_rad, m);
        let rs_s = slice::from_raw_parts(rate_sq, m);
        let out = slice::from_raw_parts_mut(out_lines, m);
        for e in 0..m {
            out[e] = recompute_admittance_c3(
                gsr_s[e], bsr_s[e], bch_s[e], gfr_s[e], bfr_s[e], gto_s[e], bto_s[e], t_s[e],
                sh_s[e], rs_s[e],
            );
        }
        0
    }))
    .unwrap_or(-1)
}

/// Recompute branch 2x2 admittance `[m][9]` from `(r, x, b_chg, tap, shift_rad, rate_sq)`.
#[no_mangle]
pub unsafe extern "C" fn ng_discrete_recompute_admittance(
    m: usize,
    r: *const f64,
    x: *const f64,
    b_chg: *const f64,
    tap: *const f64,
    shift_rad: *const f64,
    rate_sq: *const f64,
    out_lines: *mut [f64; 9],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if m == 0 {
            return 0;
        }
        if r.is_null()
            || x.is_null()
            || b_chg.is_null()
            || tap.is_null()
            || shift_rad.is_null()
            || rate_sq.is_null()
            || out_lines.is_null()
        {
            return -1;
        }
        let r_s = slice::from_raw_parts(r, m);
        let x_s = slice::from_raw_parts(x, m);
        let b_s = slice::from_raw_parts(b_chg, m);
        let t_s = slice::from_raw_parts(tap, m);
        let sh_s = slice::from_raw_parts(shift_rad, m);
        let rs_s = slice::from_raw_parts(rate_sq, m);
        let out = slice::from_raw_parts_mut(out_lines, m);
        for e in 0..m {
            out[e] = BranchAdmittance::from_pi_model(r_s[e], x_s[e], b_s[e], t_s[e], sh_s[e])
                .to_line_row(rs_s[e]);
        }
        0
    }))
    .unwrap_or(-1)
}

// ============================================================================
// 5B. Multi-Period C3 Discrete Control Sensitivity & Move Selection
//     (`native-grid-ots::c3_multi_period`)
// ============================================================================

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NgC3ShuntSpec {
    pub bus: usize,
    pub gs_step: f64,
    pub bs_step: f64,
    pub step_lb: i32,
    pub step_ub: i32,
}

impl From<NgC3ShuntSpec> for C3ShuntSpec {
    #[inline]
    fn from(s: NgC3ShuntSpec) -> Self {
        Self {
            bus: s.bus,
            gs_step: s.gs_step,
            bs_step: s.bs_step,
            step_lb: s.step_lb,
            step_ub: s.step_ub,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NgC3TransformerSpec {
    pub branch: usize,
    pub g_sr: f64,
    pub b_sr: f64,
    pub b_ch: f64,
    pub g_fr: f64,
    pub b_fr: f64,
    pub g_to: f64,
    pub b_to: f64,
    pub rate_sq: f64,
    pub tau_min: f64,
    pub tau_max: f64,
    pub tau_step: f64,
    pub phi_min: f64,
    pub phi_max: f64,
    pub phi_step: f64,
}

impl From<NgC3TransformerSpec> for C3TransformerSpec {
    #[inline]
    fn from(x: NgC3TransformerSpec) -> Self {
        Self {
            branch: x.branch,
            g_sr: x.g_sr,
            b_sr: x.b_sr,
            b_ch: x.b_ch,
            g_fr: x.g_fr,
            b_fr: x.b_fr,
            g_to: x.g_to,
            b_to: x.b_to,
            rate_sq: x.rate_sq,
            tau_min: x.tau_min,
            tau_max: x.tau_max,
            tau_step: x.tau_step,
            phi_min: x.phi_min,
            phi_max: x.phi_max,
            phi_step: x.phi_step,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NgC3MoveCandidate {
    pub period: usize,
    pub device_idx: usize,
    pub element_idx: usize,
    pub current_value: f64,
    pub target_value: f64,
    pub delta: f64,
    pub sensitivity: f64,
    pub predicted_delta_cost: f64,
    pub kind: u8,
    pub _pad: [u8; 7],
}

impl From<MultiPeriodMoveCandidate> for NgC3MoveCandidate {
    #[inline]
    fn from(m: MultiPeriodMoveCandidate) -> Self {
        Self {
            period: m.period,
            device_idx: m.device_idx,
            element_idx: m.element_idx,
            current_value: m.current_value,
            target_value: m.target_value,
            delta: m.delta,
            sensitivity: m.sensitivity,
            predicted_delta_cost: m.predicted_delta_cost,
            kind: m.kind as u8,
            _pad: [0u8; 7],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NgC3DiscreteConfig {
    pub min_predicted_gain: f64,
    pub cont_tap_step: f64,
    pub cont_phi_step: f64,
    pub max_bus_delta_bs: f64,
    pub top_k_global: usize,
    pub top_k_per_period: usize,
    pub max_shunts_per_bus: usize,
    pub n_threads: usize,
    pub max_shunt_step_delta: i32,
    pub max_tap_lattice_steps: u32,
    pub max_phi_lattice_steps: u32,
    pub gradient_scaled_continuous_steps: u8,
    pub enable_shunts: u8,
    pub enable_taps: u8,
    pub enable_phases: u8,
}

impl From<NgC3DiscreteConfig> for C3DiscreteControlConfig {
    #[inline]
    fn from(c: NgC3DiscreteConfig) -> Self {
        Self {
            min_predicted_gain: c.min_predicted_gain,
            max_shunt_step_delta: c.max_shunt_step_delta,
            cont_tap_step: c.cont_tap_step,
            max_tap_lattice_steps: c.max_tap_lattice_steps,
            cont_phi_step: c.cont_phi_step,
            max_phi_lattice_steps: c.max_phi_lattice_steps,
            top_k_global: c.top_k_global,
            top_k_per_period: c.top_k_per_period,
            max_shunts_per_bus: c.max_shunts_per_bus,
            max_bus_delta_bs: c.max_bus_delta_bs,
            gradient_scaled_continuous_steps: c.gradient_scaled_continuous_steps != 0,
            enable_shunts: c.enable_shunts != 0,
            enable_taps: c.enable_taps != 0,
            enable_phases: c.enable_phases != 0,
            n_threads: c.n_threads,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NgC3GreedySummary {
    pub total_predicted_delta_cost: f64,
    pub n_applied_moves: usize,
    pub n_shunt_moves: usize,
    pub n_tap_moves: usize,
    pub n_phase_moves: usize,
}

#[no_mangle]
pub unsafe extern "C" fn ng_ots_mp_sensitivities(
    num_periods: usize,
    num_buses: usize,
    num_branches: usize,
    ends: *const [usize; 2],
    lines: *const [f64; 9],
    lines_per_period: u8,
    tap_ratio: *const f64,
    tap_per_period: u8,
    bus_sol: *const [f64; 6],
    thermal_sol: *const [f64; 2],
    cost_scales: *const f64,
    n_cost_scales: usize,
    n_threads: usize,
    out_dj_dtap: *mut f64,
    out_dj_dphi: *mut f64,
    out_dj_dbs: *mut f64,
    out_dj_dgs: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if num_periods == 0 || num_buses == 0 {
            return 0;
        }
        if (num_branches > 0
            && (ends.is_null()
                || lines.is_null()
                || tap_ratio.is_null()
                || thermal_sol.is_null()
                || out_dj_dtap.is_null()
                || out_dj_dphi.is_null()))
            || bus_sol.is_null()
            || cost_scales.is_null()
            || out_dj_dbs.is_null()
            || out_dj_dgs.is_null()
        {
            return -1;
        }
        let ends_sl = if num_branches == 0 {
            &[]
        } else {
            slice::from_raw_parts(ends, num_branches)
        };
        let lines_ps = if num_branches == 0 {
            PeriodSlice::Shared(&[])
        } else if lines_per_period != 0 {
            PeriodSlice::PerPeriod(slice::from_raw_parts(lines, num_periods * num_branches))
        } else {
            PeriodSlice::Shared(slice::from_raw_parts(lines, num_branches))
        };
        let tap_ps = if num_branches == 0 {
            PeriodSlice::Shared(&[])
        } else if tap_per_period != 0 {
            PeriodSlice::PerPeriod(slice::from_raw_parts(tap_ratio, num_periods * num_branches))
        } else {
            PeriodSlice::Shared(slice::from_raw_parts(tap_ratio, num_branches))
        };
        let bus_sl = slice::from_raw_parts(bus_sol, num_periods * num_buses);
        let th_sl = if num_branches == 0 {
            &[]
        } else {
            slice::from_raw_parts(thermal_sol, num_periods * num_branches)
        };
        let cs_sl = slice::from_raw_parts(cost_scales, n_cost_scales);
        let dtap = if num_branches == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(out_dj_dtap, num_periods * num_branches)
        };
        let dphi = if num_branches == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(out_dj_dphi, num_periods * num_branches)
        };
        let dbs = slice::from_raw_parts_mut(out_dj_dbs, num_periods * num_buses);
        let dgs = slice::from_raw_parts_mut(out_dj_dgs, num_periods * num_buses);

        if compute_multi_period_sensitivities_into(
            num_periods,
            num_buses,
            ends_sl,
            lines_ps,
            tap_ps,
            bus_sl,
            th_sl,
            cs_sl,
            n_threads,
            dtap,
            dphi,
            dbs,
            dgs,
        )
        .is_ok()
        {
            0
        } else {
            -1
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_ots_mp_assemble_bus_shunts(
    num_periods: usize,
    num_buses: usize,
    base_bus_shunts: *const [f64; 2],
    n_shunts: usize,
    shunts: *const NgC3ShuntSpec,
    shunt_steps_t: *const i32,
    n_threads: usize,
    out_shunts: *mut [f64; 2],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if num_periods == 0 || num_buses == 0 {
            return 0;
        }
        if out_shunts.is_null()
            || (n_shunts > 0 && (shunts.is_null() || shunt_steps_t.is_null()))
        {
            return -1;
        }
        let base_opt = if base_bus_shunts.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(base_bus_shunts, num_buses))
        };
        let sh_vec: Vec<C3ShuntSpec> = if n_shunts == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(shunts, n_shunts)
                .iter()
                .copied()
                .map(C3ShuntSpec::from)
                .collect()
        };
        let steps_sl = if n_shunts == 0 {
            &[]
        } else {
            slice::from_raw_parts(shunt_steps_t, num_periods * n_shunts)
        };
        match assemble_multi_period_bus_shunts(
            num_periods,
            num_buses,
            base_opt,
            &sh_vec,
            steps_sl,
            n_threads,
        ) {
            Ok(v) => {
                slice::from_raw_parts_mut(out_shunts, num_periods * num_buses).copy_from_slice(&v);
                0
            }
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_ots_mp_recompute_admittance_c3(
    num_periods: usize,
    num_branches: usize,
    base_lines: *const [f64; 9],
    n_xfr: usize,
    transformers: *const NgC3TransformerSpec,
    xfr_tau_t: *const f64,
    xfr_phi_t: *const f64,
    xfr_active_t: *const u8,
    n_threads: usize,
    out_lines: *mut [f64; 9],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if num_periods == 0 || num_branches == 0 {
            return 0;
        }
        if base_lines.is_null()
            || out_lines.is_null()
            || (n_xfr > 0 && (transformers.is_null() || xfr_tau_t.is_null() || xfr_phi_t.is_null()))
        {
            return -1;
        }
        let base_sl = slice::from_raw_parts(base_lines, num_branches);
        let xf_vec: Vec<C3TransformerSpec> = if n_xfr == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(transformers, n_xfr)
                .iter()
                .copied()
                .map(C3TransformerSpec::from)
                .collect()
        };
        let tau_sl = if n_xfr == 0 {
            &[]
        } else {
            slice::from_raw_parts(xfr_tau_t, num_periods * n_xfr)
        };
        let phi_sl = if n_xfr == 0 {
            &[]
        } else {
            slice::from_raw_parts(xfr_phi_t, num_periods * n_xfr)
        };
        let act_opt = if xfr_active_t.is_null() || n_xfr == 0 {
            None
        } else {
            Some(slice::from_raw_parts(xfr_active_t, num_periods * n_xfr))
        };
        match recompute_multi_period_admittance_c3(
            num_periods,
            base_sl,
            &xf_vec,
            tau_sl,
            phi_sl,
            act_opt,
            n_threads,
        ) {
            Ok(v) => {
                slice::from_raw_parts_mut(out_lines, num_periods * num_branches)
                    .copy_from_slice(&v);
                0
            }
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_ots_mp_project_shunts_q_mismatch(
    num_periods: usize,
    num_buses: usize,
    bus_sol: *const [f64; 6],
    bus_q_mismatch: *const f64,
    n_shunts: usize,
    shunts: *const NgC3ShuntSpec,
    shunt_steps_t: *const i32,
    q_mismatch_tol: f64,
    n_threads: usize,
    out_new_steps: *mut i32,
    out_per_period_moved: *mut usize,
    out_n_moved: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if num_periods == 0 || num_buses == 0 {
            if !out_n_moved.is_null() {
                *out_n_moved = 0;
            }
            return 0;
        }
        if bus_sol.is_null()
            || bus_q_mismatch.is_null()
            || (n_shunts > 0
                && (shunts.is_null() || shunt_steps_t.is_null() || out_new_steps.is_null()))
        {
            return -1;
        }
        let b_sl = slice::from_raw_parts(bus_sol, num_periods * num_buses);
        let qm_sl = slice::from_raw_parts(bus_q_mismatch, num_periods * num_buses);
        let sh_vec: Vec<C3ShuntSpec> = if n_shunts == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(shunts, n_shunts)
                .iter()
                .copied()
                .map(C3ShuntSpec::from)
                .collect()
        };
        let steps_sl = if n_shunts == 0 {
            &[]
        } else {
            slice::from_raw_parts(shunt_steps_t, num_periods * n_shunts)
        };
        match project_c3_shunts_from_q_mismatch(
            num_periods,
            num_buses,
            b_sl,
            qm_sl,
            &sh_vec,
            steps_sl,
            q_mismatch_tol,
            n_threads,
        ) {
            Ok(rep) => {
                if n_shunts > 0 {
                    slice::from_raw_parts_mut(out_new_steps, num_periods * n_shunts)
                        .copy_from_slice(&rep.new_shunt_steps);
                }
                if !out_per_period_moved.is_null() {
                    slice::from_raw_parts_mut(out_per_period_moved, num_periods)
                        .copy_from_slice(&rep.per_period_moved);
                }
                if !out_n_moved.is_null() {
                    *out_n_moved = rep.n_moved;
                }
                0
            }
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_ots_mp_rank_c3_moves(
    num_periods: usize,
    num_buses: usize,
    num_branches: usize,
    ends: *const [usize; 2],
    lines: *const [f64; 9],
    lines_per_period: u8,
    bus_sol: *const [f64; 6],
    thermal_sol: *const [f64; 2],
    cost_scales: *const f64,
    n_cost_scales: usize,
    n_shunts: usize,
    shunts: *const NgC3ShuntSpec,
    shunt_steps_t: *const i32,
    n_xfr: usize,
    transformers: *const NgC3TransformerSpec,
    xfr_tau_t: *const f64,
    xfr_phi_t: *const f64,
    xfr_active_t: *const u8,
    cfg_ptr: *const NgC3DiscreteConfig,
    max_out: usize,
    out_moves: *mut NgC3MoveCandidate,
    out_total_count: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_total_count.is_null() || cfg_ptr.is_null() {
            return -1;
        }
        if num_periods == 0 || num_buses == 0 || (n_shunts == 0 && n_xfr == 0) {
            *out_total_count = 0;
            return 0;
        }
        if bus_sol.is_null()
            || cost_scales.is_null()
            || (num_branches > 0 && (ends.is_null() || lines.is_null() || thermal_sol.is_null()))
            || (n_shunts > 0 && (shunts.is_null() || shunt_steps_t.is_null()))
            || (n_xfr > 0 && (transformers.is_null() || xfr_tau_t.is_null() || xfr_phi_t.is_null()))
        {
            return -1;
        }
        let ends_sl = if num_branches == 0 {
            &[]
        } else {
            slice::from_raw_parts(ends, num_branches)
        };
        let lines_ps = if num_branches == 0 {
            PeriodSlice::Shared(&[])
        } else if lines_per_period != 0 {
            PeriodSlice::PerPeriod(slice::from_raw_parts(lines, num_periods * num_branches))
        } else {
            PeriodSlice::Shared(slice::from_raw_parts(lines, num_branches))
        };
        let bus_sl = slice::from_raw_parts(bus_sol, num_periods * num_buses);
        let th_sl = if num_branches == 0 {
            &[]
        } else {
            slice::from_raw_parts(thermal_sol, num_periods * num_branches)
        };
        let cs_sl = slice::from_raw_parts(cost_scales, n_cost_scales);
        let sh_vec: Vec<C3ShuntSpec> = if n_shunts == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(shunts, n_shunts)
                .iter()
                .copied()
                .map(C3ShuntSpec::from)
                .collect()
        };
        let steps_sl = if n_shunts == 0 {
            &[]
        } else {
            slice::from_raw_parts(shunt_steps_t, num_periods * n_shunts)
        };
        let xf_vec: Vec<C3TransformerSpec> = if n_xfr == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(transformers, n_xfr)
                .iter()
                .copied()
                .map(C3TransformerSpec::from)
                .collect()
        };
        let tau_sl = if n_xfr == 0 {
            &[]
        } else {
            slice::from_raw_parts(xfr_tau_t, num_periods * n_xfr)
        };
        let phi_sl = if n_xfr == 0 {
            &[]
        } else {
            slice::from_raw_parts(xfr_phi_t, num_periods * n_xfr)
        };
        let act_opt = if xfr_active_t.is_null() || n_xfr == 0 {
            None
        } else {
            Some(slice::from_raw_parts(xfr_active_t, num_periods * n_xfr))
        };
        let cfg = C3DiscreteControlConfig::from(*cfg_ptr);

        match rank_multi_period_c3_moves(
            num_periods,
            num_buses,
            ends_sl,
            lines_ps,
            bus_sl,
            th_sl,
            cs_sl,
            &sh_vec,
            steps_sl,
            &xf_vec,
            tau_sl,
            phi_sl,
            act_opt,
            &cfg,
        ) {
            Ok(moves) => {
                *out_total_count = moves.len();
                let n_write = moves.len().min(max_out);
                if !out_moves.is_null() && n_write > 0 {
                    let dst = slice::from_raw_parts_mut(out_moves, n_write);
                    for (i, mv) in moves.iter().take(n_write).enumerate() {
                        dst[i] = NgC3MoveCandidate::from(*mv);
                    }
                }
                0
            }
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ng_ots_mp_select_c3_greedy_steps(
    num_periods: usize,
    num_buses: usize,
    num_branches: usize,
    ends: *const [usize; 2],
    lines: *const [f64; 9],
    lines_per_period: u8,
    bus_sol: *const [f64; 6],
    thermal_sol: *const [f64; 2],
    cost_scales: *const f64,
    n_cost_scales: usize,
    n_shunts: usize,
    shunts: *const NgC3ShuntSpec,
    shunt_steps_t: *const i32,
    n_xfr: usize,
    transformers: *const NgC3TransformerSpec,
    xfr_tau_t: *const f64,
    xfr_phi_t: *const f64,
    xfr_active_t: *const u8,
    cfg_ptr: *const NgC3DiscreteConfig,
    out_new_shunt_steps: *mut i32,
    out_new_xfr_tau: *mut f64,
    out_new_xfr_phi: *mut f64,
    out_per_period_pred: *mut f64,
    out_summary: *mut NgC3GreedySummary,
    max_moves: usize,
    out_applied_moves: *mut NgC3MoveCandidate,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if cfg_ptr.is_null() || out_summary.is_null() {
            return -1;
        }
        if num_periods == 0 || num_buses == 0 {
            *out_summary = NgC3GreedySummary::default();
            return 0;
        }
        if bus_sol.is_null()
            || cost_scales.is_null()
            || (num_branches > 0 && (ends.is_null() || lines.is_null() || thermal_sol.is_null()))
            || (n_shunts > 0
                && (shunts.is_null() || shunt_steps_t.is_null() || out_new_shunt_steps.is_null()))
            || (n_xfr > 0
                && (transformers.is_null()
                    || xfr_tau_t.is_null()
                    || xfr_phi_t.is_null()
                    || out_new_xfr_tau.is_null()
                    || out_new_xfr_phi.is_null()))
        {
            return -1;
        }
        let ends_sl = if num_branches == 0 {
            &[]
        } else {
            slice::from_raw_parts(ends, num_branches)
        };
        let lines_ps = if num_branches == 0 {
            PeriodSlice::Shared(&[])
        } else if lines_per_period != 0 {
            PeriodSlice::PerPeriod(slice::from_raw_parts(lines, num_periods * num_branches))
        } else {
            PeriodSlice::Shared(slice::from_raw_parts(lines, num_branches))
        };
        let bus_sl = slice::from_raw_parts(bus_sol, num_periods * num_buses);
        let th_sl = if num_branches == 0 {
            &[]
        } else {
            slice::from_raw_parts(thermal_sol, num_periods * num_branches)
        };
        let cs_sl = slice::from_raw_parts(cost_scales, n_cost_scales);
        let sh_vec: Vec<C3ShuntSpec> = if n_shunts == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(shunts, n_shunts)
                .iter()
                .copied()
                .map(C3ShuntSpec::from)
                .collect()
        };
        let steps_sl = if n_shunts == 0 {
            &[]
        } else {
            slice::from_raw_parts(shunt_steps_t, num_periods * n_shunts)
        };
        let xf_vec: Vec<C3TransformerSpec> = if n_xfr == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(transformers, n_xfr)
                .iter()
                .copied()
                .map(C3TransformerSpec::from)
                .collect()
        };
        let tau_sl = if n_xfr == 0 {
            &[]
        } else {
            slice::from_raw_parts(xfr_tau_t, num_periods * n_xfr)
        };
        let phi_sl = if n_xfr == 0 {
            &[]
        } else {
            slice::from_raw_parts(xfr_phi_t, num_periods * n_xfr)
        };
        let act_opt = if xfr_active_t.is_null() || n_xfr == 0 {
            None
        } else {
            Some(slice::from_raw_parts(xfr_active_t, num_periods * n_xfr))
        };
        let cfg = C3DiscreteControlConfig::from(*cfg_ptr);

        match select_c3_greedy_batch_steps(
            num_periods,
            num_buses,
            ends_sl,
            lines_ps,
            bus_sl,
            th_sl,
            cs_sl,
            &sh_vec,
            steps_sl,
            &xf_vec,
            tau_sl,
            phi_sl,
            act_opt,
            &cfg,
        ) {
            Ok(prop) => {
                if n_shunts > 0 {
                    slice::from_raw_parts_mut(out_new_shunt_steps, num_periods * n_shunts)
                        .copy_from_slice(&prop.new_shunt_steps);
                }
                if n_xfr > 0 {
                    slice::from_raw_parts_mut(out_new_xfr_tau, num_periods * n_xfr)
                        .copy_from_slice(&prop.new_xfr_tau);
                    slice::from_raw_parts_mut(out_new_xfr_phi, num_periods * n_xfr)
                        .copy_from_slice(&prop.new_xfr_phi);
                }
                if !out_per_period_pred.is_null() {
                    slice::from_raw_parts_mut(out_per_period_pred, num_periods)
                        .copy_from_slice(&prop.per_period_predicted_delta_cost);
                }
                let n_write = prop.applied_moves.len().min(max_moves);
                if !out_applied_moves.is_null() && n_write > 0 {
                    let dst = slice::from_raw_parts_mut(out_applied_moves, n_write);
                    for (i, mv) in prop.applied_moves.iter().take(n_write).enumerate() {
                        dst[i] = NgC3MoveCandidate::from(*mv);
                    }
                }
                *out_summary = NgC3GreedySummary {
                    total_predicted_delta_cost: prop.total_predicted_delta_cost,
                    n_applied_moves: prop.applied_moves.len(),
                    n_shunt_moves: prop.n_shunt_moves,
                    n_tap_moves: prop.n_tap_moves,
                    n_phase_moves: prop.n_phase_moves,
                };
                0
            }
            Err(_) => -1,
        }
    }))
    .unwrap_or(-1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pi_refinement_rejects_null_buffers_and_invalid_endpoints() {
        let edges = [[0usize, 2]];
        let buses = [[0., 0., 0.9, 1.1, -1., 1.]; 2];
        let lines = [[0., -10., 0., 10., 0., -10., 0., 10., 1.]];
        let pi = [[0., 0.1, 0., 1., 0., 1.]];
        let load = [[0.; 2]; 2];
        let mut bus = [[1., 0., 0., 0., 0., 0.]; 2];
        let mut gen = [[0.; 4]];
        let mut metrics = [0.; 15];
        for ptr in [std::ptr::null(), edges.as_ptr()] {
            unsafe {
                let rc = ng_opf_polish_hard(
                    2,
                    1,
                    1,
                    ptr,
                    buses.as_ptr(),
                    lines.as_ptr(),
                    pi.as_ptr(),
                    [[0.; 7]].as_ptr(),
                    load.as_ptr(),
                    bus.as_mut_ptr(),
                    gen.as_mut_ptr(),
                    [[0.; 2]].as_ptr(),
                    [0.].as_ptr(),
                    1e-9,
                );
                assert!(rc < 0);
                let rc = ng_opf_audit_pi(
                    2,
                    1,
                    1,
                    ptr,
                    buses.as_ptr(),
                    pi.as_ptr(),
                    [[-1., 1.]].as_ptr(),
                    [[0.; 8]].as_ptr(),
                    1.,
                    load.as_ptr(),
                    bus.as_ptr(),
                    gen.as_ptr(),
                    [[0.; 2]].as_ptr(),
                    [0.].as_ptr(),
                    1e-9,
                    metrics.as_mut_ptr(),
                );
                assert!(rc <= 0);
                assert_eq!(metrics[0], 0.);
            }
        }
    }

    #[test]
    fn test_ffi_abi_version_and_topology() {
        assert_eq!(ng_abi_version(), 3);
        let edges = [[0usize, 1], [1, 2], [2, 0], [2, 3]];
        let comps = unsafe { ng_connected_components(4, 4, edges.as_ptr()) };
        assert_eq!(comps, 1);
        let mut bridges = [0u8; 4];
        let rc = unsafe { ng_find_bridges(4, 4, edges.as_ptr(), std::ptr::null(), bridges.as_mut_ptr()) };
        assert_eq!(rc, 0);
        assert_eq!(bridges, [0, 0, 0, 1]);

        let open = [0usize];
        let mut summary = [0usize; 5];
        let rc2 = unsafe {
            ng_ots_check_scots_topology(4, 4, edges.as_ptr(), open.as_ptr(), 1, summary.as_mut_ptr())
        };
        assert_eq!(rc2, 0);
        assert_eq!(summary[0], 1); // still 1-connected
        assert_eq!(summary[2], 0); // edge 0 was not a bridge
        assert_eq!(summary[3], 2); // edges 1 and 2 became new bridges
        assert_eq!(summary[4], 0); // 2-edge connectivity not preserved
    }

    #[test]
    fn terminal_abi_rejects_missing_handle_and_tables() {
        use std::ptr::{null, null_mut};
        unsafe {
            assert_eq!(ng_opfs_set_terminal_limits(null_mut(), 1, null()), -1);
            let mut out = [42.0; 15];
            assert_eq!(
                ng_opf_audit_terminals(
                    2, 1, 1, null(), null(), null(), null(), null(), null(), 1.0,
                    null(), null(), null(), null(), null(), 1e-7, out.as_mut_ptr(),
                ),
                -1
            );
            assert_eq!(out, [42.0; 15]);
        }
    }

    #[test]
    fn test_ffi_abi_features_and_extended_exports() {
        assert_eq!(ng_abi_version(), 3);
        let feats = ng_abi_features();
        assert_eq!(
            feats,
            NG_FEAT_BUS_PQ_SOFT
                | NG_FEAT_HVDC
                | NG_FEAT_MP_EXTENDED
                | NG_FEAT_DISCRETE_EX
                | NG_FEAT_BATCH_OPF
                | NG_FEAT_DC_LODF
                | NG_FEAT_C3_MULTI_PERIOD_OTS
                | NG_FEAT_AC_PI_REFINEMENT
                | NG_FEAT_TERMINAL_LIMITS
                | if cfg!(feature = "native-lu") { NG_FEAT_POWER_FLOW } else { 0 }
                | if cfg!(feature = "native-hsl") { NG_FEAT_SELECTED_INV } else { 0 }
        );
        assert_eq!(feats, 0x1FF | ((cfg!(feature = "native-lu") as u64) << 9)
                               | ((cfg!(feature = "native-hsl") as u64) << 10));
        // Verify exact C ABI struct sizes (no surprise padding on 64-bit)
        assert_eq!(std::mem::size_of::<NgLodfViolation>(), 72);
        assert_eq!(std::mem::size_of::<NgLodfScreenSummary>(), 48);
        assert_eq!(std::mem::size_of::<NgC3ShuntSpec>(), 32);
        assert_eq!(std::mem::size_of::<NgC3TransformerSpec>(), 120);
        assert_eq!(std::mem::size_of::<NgC3MoveCandidate>(), 72);
        assert_eq!(std::mem::size_of::<NgC3DiscreteConfig>(), 80);
        assert_eq!(std::mem::size_of::<NgC3GreedySummary>(), 40);

        // Null-pointer safety checks on existing & Wave 2 FFI entrypoints
        unsafe {
            assert_eq!(ng_opf_set_bus_pq_soft(std::ptr::null_mut(), std::ptr::null()), -1);
            assert_eq!(ng_opf_get_bus_pq_slacks(std::ptr::null(), std::ptr::null_mut()), -1);
            assert_eq!(ng_opf_set_hvdc(std::ptr::null_mut(), 0, std::ptr::null(), std::ptr::null()), -1);
            assert_eq!(ng_opf_get_hvdc_aux(std::ptr::null(), std::ptr::null_mut()), -1);
            assert_eq!(ng_opfs_plan_id(std::ptr::null()), 0);
            assert_eq!(ng_opfs_update_bus_shunts(std::ptr::null_mut(), std::ptr::null()), -1);
            assert_eq!(ng_opfs_update_lines(std::ptr::null_mut(), std::ptr::null()), -1);
            assert_eq!(ng_opfs_update_gens(std::ptr::null_mut(), std::ptr::null()), -1);
            assert_eq!(ng_batch_opf_plan_id(std::ptr::null()), 0);
            assert_eq!(ng_batch_opf_solve(std::ptr::null(), std::ptr::null()), -1);
            assert_eq!(ng_lodf_stats(std::ptr::null(), std::ptr::null_mut()), -1);
            assert_eq!(ng_lodf_screen_multi_period(std::ptr::null(), std::ptr::null()), -1);
            assert_eq!(ng_sparse_lodf_stats(std::ptr::null(), std::ptr::null_mut()), -1);
            assert_eq!(ng_sparse_lodf_screen_multi_period(std::ptr::null(), std::ptr::null()), -1);
            assert_eq!(ng_mp_num_ramps(std::ptr::null()), 0);
            assert_eq!(ng_mp_set_dt_periods(std::ptr::null_mut(), std::ptr::null()), -1);
            assert_eq!(ng_mp_set_bus_pq_soft(std::ptr::null_mut(), std::ptr::null()), -1);
            assert_eq!(ng_mp_set_energy_windows(std::ptr::null_mut(), 0, std::ptr::null(), std::ptr::null()), -1);
            assert_eq!(
                ng_discrete_sensitivities_ex(
                    0, 0, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    std::ptr::null(), std::ptr::null(), 1.0,
                    std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(
                ng_discrete_recompute_admittance_c3(
                    0, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null_mut()
                ),
                0
            );
            assert_eq!(
                ng_ots_mp_rank_c3_moves(
                    0, 0, 0, std::ptr::null(), std::ptr::null(), 0,
                    std::ptr::null(), std::ptr::null(), std::ptr::null(), 0,
                    0, std::ptr::null(), std::ptr::null(), 0, std::ptr::null(),
                    std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    std::ptr::null(), 0, std::ptr::null_mut(), std::ptr::null_mut()
                ),
                -1
            );
        }
    }

    #[test]
    fn test_ffi_wave2_batch_opf_lodf_and_ots_roundtrip() {
        // 3-bus ring network: verify in-place OpfSolver zero-rebuild, BatchOpfSolver T=1 & T=3,
        // DcLodfScreener + SparseLodfMatrix parity, and multi-period C3 OTS functions.
        let ends = [[0usize, 1], [1, 2], [0, 2]];
        let y = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let lines = [y.to_line_row(1.0); 3];
        let buses = [
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let gens = [
            [0.0, 0.0, 2.0, -1.0, 1.0, 0.05, 0.50],
            [1.0, 0.0, 2.0, -1.0, 1.0, 0.10, 1.00],
        ];
        let load = [[0.0, 0.0], [0.2, 0.05], [0.8, 0.20]];

        unsafe {
            // 1. In-place OpfSolver update preserves exact SymbolicPlan Arc pointer
            let opfs = ng_opfs_create(
                3, 3, 2, 0, ends.as_ptr(), buses.as_ptr(), lines.as_ptr(), gens.as_ptr(),
                std::ptr::null(), std::ptr::null(),
            );
            assert!(!opfs.is_null());
            let pid0 = ng_opfs_plan_id(opfs);
            assert_ne!(pid0, 0);
            let shunts_new = [[0.0, 0.01], [0.0, 0.02], [0.0, 0.03]];
            assert_eq!(ng_opfs_update_bus_shunts(opfs, shunts_new.as_ptr()), 0);
            assert_eq!(ng_opfs_update_lines(opfs, lines.as_ptr()), 0);
            assert_eq!(ng_opfs_update_gens(opfs, gens.as_ptr()), 0);
            assert_eq!(ng_opfs_plan_id(opfs), pid0);
            let mut b_io = [[1.0, 0.0, -0.3, 0.0, 0.0, 0.0]; 3];
            let mut g_io = [[0.5, 0.1, 0.0, 0.0]; 2];
            let mut th_io = [[0.0; 2]; 3];
            let it = ng_opfs_solve(
                opfs, load.as_ptr(), b_io.as_mut_ptr(), g_io.as_mut_ptr(), th_io.as_mut_ptr(),
                std::ptr::null_mut(), std::ptr::null_mut(), 120, 1e-6, 1e-8, 0.2, 0,
            );
            assert!(it >= 0);
            ng_opfs_destroy(opfs);

            // 2. BatchOpfSolver T=2 parallel solve
            let bopf = ng_batch_opf_create(
                3, 3, 2, 0, ends.as_ptr(), buses.as_ptr(), lines.as_ptr(), gens.as_ptr(),
                std::ptr::null(), std::ptr::null(),
            );
            assert!(!bopf.is_null());
            assert_ne!(ng_batch_opf_plan_id(bopf), 0);
            let loads_2 = [
                [0.0, 0.0], [0.2, 0.05], [0.8, 0.20],
                [0.0, 0.0], [0.25, 0.06], [0.9, 0.22],
            ];
            let mut out_it = [0i32; 2];
            let mut out_bus = [[0.0; 6]; 6];
            let mut out_gen = [[0.0; 4]; 4];
            let mut out_th = [[0.0; 2]; 6];
            let args = NgBatchOpfSolveArgs {
                n_periods: 2,
                max_steps: 120,
                num_threads: 2,
                damping: 1e-6,
                tol: 1e-8,
                push: 0.2,
                loads: loads_2.as_ptr(),
                buses: std::ptr::null(),
                bus_shunts: std::ptr::null(),
                lines: std::ptr::null(),
                gens: std::ptr::null(),
                hvdc_params: std::ptr::null(),
                soft_thermal: std::ptr::null(),
                soft_voltage: std::ptr::null(),
                soft_bus_pq: std::ptr::null(),
                soft_period_mask: std::ptr::null(),
                angle_limits: std::ptr::null(),
                init_bus: std::ptr::null(),
                init_gen: std::ptr::null(),
                init_thermal: std::ptr::null(),
                init_hvdc: std::ptr::null(),
                out_iters: out_it.as_mut_ptr(),
                out_bus: out_bus.as_mut_ptr(),
                out_gen: out_gen.as_mut_ptr(),
                out_thermal: out_th.as_mut_ptr(),
                out_angle_dual: std::ptr::null_mut(),
                out_hvdc: std::ptr::null_mut(),
                out_hvdc_aux: std::ptr::null_mut(),
                out_thermal_slacks: std::ptr::null_mut(),
                out_voltage_slacks: std::ptr::null_mut(),
                out_bus_pq_slacks: std::ptr::null_mut(),
                recovery: 0,
                auto_recovery: 1,
                soft_thermal_per_period: 0,
                soft_voltage_per_period: 0,
                soft_bus_pq_per_period: 0,
                angle_per_period: 0,
                _pad: [0; 2],
                out_final_err: std::ptr::null_mut(),
                deadline_s: 0.0,
            };
            assert_eq!(ng_batch_opf_solve(bopf, &args), 2);
            assert!(out_it[0] >= 0 && out_it[1] >= 0);
            ng_batch_opf_destroy(bopf);

            // 3. DcLodfScreener + SparseLodfMatrix parity
            let b_dc = [10.0, 10.0, 10.0];
            let scr = ng_lodf_create(
                3, 3, ends.as_ptr(), b_dc.as_ptr(), std::ptr::null(), 1, 0, 0, 1e-7,
            );
            assert!(!scr.is_null());
            let mut st = [0usize; 4];
            assert_eq!(ng_lodf_stats(scr, st.as_mut_ptr()), 0);
            assert_eq!((st[0], st[1], st[2]), (3, 3, 1));
            let ctgs = [0usize, 1, 2];
            let f_base = [0.4, 0.5, 0.3, 0.35, 0.6, 0.7]; // E=3, T=2 branch-major
            let s_max = [0.7, 0.7, 0.7];
            let dt = [1.0, 1.0];
            let mut sum_d = NgLodfScreenSummary::default();
            let mut viols_d = [NgLodfViolation::default(); 8];
            let s_args = NgLodfScreenArgs {
                contingencies: ctgs.as_ptr(),
                n_contingencies: 3,
                n_periods: 2,
                f_base: f_base.as_ptr(),
                q_base: std::ptr::null(),
                s_max_ctg: s_max.as_ptr(),
                c_s: 1000.0,
                dt: dt.as_ptr(),
                top_m: 8,
                cut_tol: 1e-9,
                min_cut_lodf: 0.0,
                num_threads: 2,
                out_ctg_status: std::ptr::null_mut(),
                out_max_overload: std::ptr::null_mut(),
                out_sum_overload: std::ptr::null_mut(),
                out_penalty_cost: std::ptr::null_mut(),
                out_period_worst_penalty: std::ptr::null_mut(),
                out_period_avg_penalty: std::ptr::null_mut(),
                out_violations: viols_d.as_mut_ptr(),
                out_summary: &mut sum_d,
            };
            assert_eq!(ng_lodf_screen_multi_period(scr, &s_args), 0);
            assert!(sum_d.global_max_overload > 0.1 && sum_d.n_violations > 0);

            let sp = ng_lodf_build_sparse(scr, ctgs.as_ptr(), 3, 0.0, 2);
            assert!(!sp.is_null());
            let mut sum_s = NgLodfScreenSummary::default();
            let mut viols_s = [NgLodfViolation::default(); 8];
            let mut s_args2 = s_args;
            s_args2.out_summary = &mut sum_s;
            s_args2.out_violations = viols_s.as_mut_ptr();
            assert_eq!(ng_sparse_lodf_screen_multi_period(sp, &s_args2), 0);
            assert!((sum_d.total_c3_penalty - sum_s.total_c3_penalty).abs() < 1e-10);
            ng_sparse_lodf_destroy(sp);
            ng_lodf_destroy(scr);

            // 4. Multi-period OTS sensitivities
            let taps = [1.0; 3];
            let cs = [2000.0];
            let mut dj_dtap = [0.0; 6];
            let mut dj_dphi = [0.0; 6];
            let mut dj_dbs = [0.0; 6];
            let mut dj_dgs = [0.0; 6];
            assert_eq!(
                ng_ots_mp_sensitivities(
                    2, 3, 3, ends.as_ptr(), lines.as_ptr(), 0, taps.as_ptr(), 0,
                    out_bus.as_ptr(), out_th.as_ptr(), cs.as_ptr(), 1, 2,
                    dj_dtap.as_mut_ptr(), dj_dphi.as_mut_ptr(),
                    dj_dbs.as_mut_ptr(), dj_dgs.as_mut_ptr(),
                ),
                0
            );
            assert!(dj_dbs.iter().all(|v| v.is_finite()));
            assert!(dj_dgs.iter().all(|v| v.is_finite()));
        }
    }
}
