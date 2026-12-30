//! Batch multi-period parallel AC-OPF solver (`rayon`) sharing a single min-fill ordering
//! and immutable `Arc<SymbolicPlan>` across all `T` periods with per-worker workspace reuse.

use std::sync::Arc;

use rayon::prelude::*;

use crate::opf::{self, SharedGridTopology};
use crate::plan::{fast_min_fill_and_postorder, SymbolicPlan};
use crate::topology::connected_components;
use crate::types::{HvdcSpec, OpfOptions, SoftTcrpConfig};

/// Per-period input specification for batch multi-period AC-OPF solves.
///
/// All slices are in ORIGINAL (unranked) bus/branch/generator/HVDC indexing.
/// Optional fields inherit the base network tables passed when constructing `BatchOpfSolver`.
#[derive(Clone, Debug)]
pub struct PeriodInput<'a> {
    /// Bus active/reactive loads `[n][2]` = `[pd, qd]` (required).
    pub load: &'a [[f64; 2]],
    /// Optional per-period bus table `[n][6]` = `[gs, bs, vmin, vmax, amin, amax]`.
    pub buses: Option<&'a [[f64; 6]]>,
    /// Optional per-period bus shunt overrides `[n][2]` = `[gs, bs]` (ignored if `buses` is `Some`).
    pub bus_shunts: Option<&'a [[f64; 2]]>,
    /// Optional per-period branch admittance & rate table `[m][9]`.
    pub lines: Option<&'a [[f64; 9]]>,
    /// Optional per-period generator table `[g][7]` = `[bus_orig, pmin, pmax, qmin, qmax, c2_scaled, c1_scaled]`.
    pub gens: Option<&'a [[f64; 7]]>,
    /// Optional per-period HVDC bounds/params `[n_dc]` (endpoints must match base HVDC topology).
    pub hvdc: Option<&'a [HvdcSpec]>,
    /// Optional per-period 2-tier elastic TCRP slacks (thermal, voltage, bus P/Q).
    pub soft_tcrp: Option<&'a SoftTcrpConfig>,
    /// Optional per-period branch angle limits & initial duals `[m][3]` = `[amin, amax, mu_init]`.
    pub angle_limits: Option<&'a [[f64; 3]]>,
    /// Optional warm start for bus primal/dual state `[n][6]` (flat start if `None`).
    pub init_bus: Option<&'a [[f64; 6]]>,
    /// Optional warm start for generator primal/dual state `[g][4]` (midpoint start if `None`).
    pub init_gen: Option<&'a [[f64; 4]]>,
    /// Optional warm start for branch thermal duals `[m][2]` (zeros if `None`).
    pub init_thermal: Option<&'a [[f64; 2]]>,
    /// Optional warm start for HVDC primal/dual state `[n_dc][6]` (midpoint/zero start if `None`).
    pub init_hvdc: Option<&'a [[f64; 6]]>,
    /// Optional per-period solver options override (uses batch `opts` when `None`).
    pub opts: Option<OpfOptions>,
}

impl<'a> PeriodInput<'a> {
    /// Construct a minimal `PeriodInput` with only `load` specified (all other fields `None`).
    pub fn from_load(load: &'a [[f64; 2]]) -> Self {
        Self {
            load,
            buses: None,
            bus_shunts: None,
            lines: None,
            gens: None,
            hvdc: None,
            soft_tcrp: None,
            angle_limits: None,
            init_bus: None,
            init_gen: None,
            init_thermal: None,
            init_hvdc: None,
            opts: None,
        }
    }
}

/// Output of solving a single period in a multi-period AC-OPF batch (all arrays in ORIGINAL indexing).
#[derive(Clone, Debug)]
pub struct PeriodOutput {
    /// Converged iteration count (`>= 0`) or negative non-convergence code (`< 0`).
    pub iters: i32,
    /// `true` iff `iters >= 0`.
    pub converged: bool,
    /// Final finite KKT residual from the solver trace (`f64::INFINITY` if none).
    pub final_err: f64,
    /// Bus primal/dual solution `[n][6]` = `[vm, va, lp, lq, mv, ma]`.
    pub bus: Vec<[f64; 6]>,
    /// Generator primal/dual solution `[g][4]` = `[pg, qg, mp, mq]`.
    pub gen: Vec<[f64; 4]>,
    /// Branch thermal duals `[m][2]` = `[mu_sf, mu_st]`.
    pub thermal: Vec<[f64; 2]>,
    /// Branch angle duals `[m]` (empty if `angle_limits` was `None`).
    pub angle_dual: Vec<f64>,
    /// HVDC primal/dual solution `[n_dc][6]` (empty if `n_dc == 0`).
    pub hvdc: Vec<[f64; 6]>,
    /// HVDC auxiliary state `[n_dc][8]` (empty if `n_dc == 0`).
    pub hvdc_aux: Vec<[f64; 8]>,
    /// Elastic thermal slacks `[m][4]` (empty unless soft thermal enabled for this period).
    pub thermal_slacks: Vec<[f64; 4]>,
    /// Elastic voltage slacks `[n][10]` (empty unless soft voltage enabled for this period).
    pub voltage_slacks: Vec<[f64; 10]>,
    /// Elastic bus P/Q slacks `[n][16]` (empty unless soft bus P/Q enabled for this period).
    pub bus_pq_slacks: Vec<[f64; 16]>,
}

/// Reusable multi-period parallel AC-OPF solver.
///
/// Builds the min-fill bus ordering and supernodal `Arc<SymbolicPlan>` ONCE, then solves
/// arbitrary batches of `T` periods in parallel via `rayon` with per-worker workspace reuse
/// and zero internal thread-pool lock contention.
pub struct BatchOpfSolver {
    topo: Arc<SharedGridTopology>,
    n: usize,
    m: usize,
    g: usize,
    n_dc: usize,
    rank: Vec<usize>,
    order: Vec<usize>,
    base_buses_r: Vec<[f64; 6]>,
    base_lines_orig: Vec<[f64; 9]>,
    base_gens_r: Vec<[f64; 7]>,
    base_hvdc_ends_r: Vec<[usize; 2]>,
    base_hvdc_params: Vec<[f64; 12]>,
}

#[inline]
fn midpoint_bound(lo: f64, hi: f64) -> f64 {
    if lo.is_finite() && hi.is_finite() {
        0.5 * (lo + hi)
    } else if lo.is_finite() {
        lo
    } else if hi.is_finite() {
        hi
    } else {
        0.0
    }
}

struct PeriodWorker {
    grid: Box<opf::Grid>,
    buses_r: Vec<[f64; 6]>,
    shunts_r: Vec<[f64; 2]>,
    gens_r: Vec<[f64; 7]>,
    load_r: Vec<[f64; 2]>,
    bus_r: Vec<[f64; 6]>,
    bus_r_init: Vec<[f64; 6]>,
    hvdc_params: Vec<[f64; 12]>,
    vsoft_r: Vec<[f64; 3]>,
    pqsoft_r: Vec<[f64; 6]>,
    trace: Vec<f64>,
    vslacks_r: Vec<[f64; 10]>,
    pqslacks_r: Vec<[f64; 16]>,
    dirty_buses: bool,
    dirty_lines: bool,
    dirty_gens: bool,
    dirty_hvdc: bool,
    has_tsoft: bool,
    has_vsoft: bool,
    has_pqsoft: bool,
}

impl PeriodWorker {
    fn new(parent: &BatchOpfSolver, threads_override: Option<usize>) -> Result<Self, &'static str> {
        let grid = opf::Grid::from_shared_topology(
            &parent.topo,
            &parent.base_buses_r,
            &parent.base_lines_orig,
            &parent.base_gens_r,
            &parent.base_hvdc_params,
            threads_override,
        )?;
        Ok(Self {
            grid,
            buses_r: vec![[0.0; 6]; parent.n],
            shunts_r: vec![[0.0; 2]; parent.n],
            gens_r: vec![[0.0; 7]; parent.g],
            load_r: vec![[0.0; 2]; parent.n],
            bus_r: vec![[0.0; 6]; parent.n],
            bus_r_init: Vec::new(),
            hvdc_params: vec![[0.0; 12]; parent.n_dc],
            vsoft_r: Vec::new(),
            pqsoft_r: Vec::new(),
            trace: Vec::new(),
            vslacks_r: Vec::new(),
            pqslacks_r: Vec::new(),
            dirty_buses: false,
            dirty_lines: false,
            dirty_gens: false,
            dirty_hvdc: false,
            has_tsoft: false,
            has_vsoft: false,
            has_pqsoft: false,
        })
    }

    fn apply_period_params(
        &mut self,
        parent: &BatchOpfSolver,
        period: &PeriodInput<'_>,
    ) -> Result<(bool, bool, bool), &'static str> {
        // 1. Buses / bus shunts
        if let Some(buses) = period.buses {
            for (rk, &orig) in parent.order.iter().enumerate() {
                self.buses_r[rk] = buses[orig];
            }
            self.grid.update_buses_ranked(&self.buses_r)?;
            self.dirty_buses = true;
        } else if let Some(shunts) = period.bus_shunts {
            if self.dirty_buses {
                self.grid.update_buses_ranked(&parent.base_buses_r)?;
            }
            for (rk, &orig) in parent.order.iter().enumerate() {
                self.shunts_r[rk] = shunts[orig];
            }
            self.grid.update_bus_shunts_ranked(&self.shunts_r)?;
            self.dirty_buses = true;
        } else if self.dirty_buses {
            self.grid.update_buses_ranked(&parent.base_buses_r)?;
            self.dirty_buses = false;
        }

        // 2. Lines
        if let Some(lines) = period.lines {
            self.grid.update_lines_orig(lines)?;
            self.dirty_lines = true;
        } else if self.dirty_lines {
            self.grid.update_lines_orig(&parent.base_lines_orig)?;
            self.dirty_lines = false;
        }

        // 3. Generators
        if let Some(gens) = period.gens {
            for (gi, row) in gens.iter().enumerate() {
                let b_orig = row[0] as usize;
                if row[0] < 0.0 || b_orig >= parent.n {
                    return Err("invalid generator bus index");
                }
                let mut out = *row;
                out[0] = parent.rank[b_orig] as f64;
                self.gens_r[gi] = out;
            }
            self.grid.update_gens_ranked(&self.gens_r)?;
            self.dirty_gens = true;
        } else if self.dirty_gens {
            self.grid.update_gens_ranked(&parent.base_gens_r)?;
            self.dirty_gens = false;
        }

        // 4. HVDC parameters (topology fixed; endpoints must match base HVDC topology)
        if let Some(hvdc) = period.hvdc {
            if hvdc.len() != parent.n_dc {
                return Err("HVDC count mismatch with batch topology");
            }
            if parent.n_dc > 0 {
                for (d, &h) in hvdc.iter().enumerate() {
                    if h.fr_bus >= parent.n || h.to_bus >= parent.n || h.fr_bus == h.to_bus {
                        return Err("invalid HVDC bus endpoints");
                    }
                    let [a_exp, b_exp] = parent.base_hvdc_ends_r[d];
                    if parent.rank[h.fr_bus] != a_exp || parent.rank[h.to_bus] != b_exp {
                        return Err("per-period HVDC endpoints must match base topology");
                    }
                    self.hvdc_params[d] = h.to_raw().1;
                }
                self.grid
                    .update_hvdc_params_ranked(&parent.base_hvdc_ends_r, &self.hvdc_params)?;
                self.dirty_hvdc = true;
            }
        } else if self.dirty_hvdc {
            self.grid
                .update_hvdc_params_ranked(&parent.base_hvdc_ends_r, &parent.base_hvdc_params)?;
            self.dirty_hvdc = false;
        }

        // 5. Soft TCRP slacks (thermal, voltage, bus P/Q)
        let grid_ptr: *mut opf::Grid = &mut *self.grid;
        let (want_th, want_v, want_pq) = match period.soft_tcrp {
            Some(cfg) => (
                cfg.thermal.is_some(),
                cfg.voltage.is_some(),
                cfg.bus_pq.is_some(),
            ),
            None => (false, false, false),
        };

        if let Some(cfg) = period.soft_tcrp {
            if let Some(th) = &cfg.thermal {
                if th.len() != parent.m {
                    return Err("thermal TCRP length mismatch");
                }
                let rc = unsafe { opf::set_thermal_soft(grid_ptr, th.as_ptr()) };
                if rc != 0 {
                    return Err("invalid thermal TCRP specification");
                }
                self.has_tsoft = true;
            } else if self.has_tsoft {
                unsafe { opf::set_thermal_soft(grid_ptr, std::ptr::null()) };
                self.has_tsoft = false;
            }

            if let Some(vs) = &cfg.voltage {
                if vs.len() != parent.n {
                    return Err("voltage TCRP length mismatch");
                }
                self.vsoft_r.resize(parent.n, [0.0; 3]);
                for (rk, &orig) in parent.order.iter().enumerate() {
                    self.vsoft_r[rk] = vs[orig];
                }
                let rc = unsafe { opf::set_voltage_soft(grid_ptr, self.vsoft_r.as_ptr()) };
                if rc != 0 {
                    return Err("invalid voltage TCRP specification");
                }
                self.has_vsoft = true;
            } else if self.has_vsoft {
                unsafe { opf::set_voltage_soft(grid_ptr, std::ptr::null()) };
                self.has_vsoft = false;
            }

            if let Some(pq) = &cfg.bus_pq {
                if pq.len() != parent.n {
                    return Err("bus P/Q TCRP length mismatch");
                }
                self.pqsoft_r.resize(parent.n, [0.0; 6]);
                for (rk, &orig) in parent.order.iter().enumerate() {
                    self.pqsoft_r[rk] = pq[orig];
                }
                let rc = unsafe { opf::set_bus_pq_soft(grid_ptr, self.pqsoft_r.as_ptr()) };
                if rc != 0 {
                    return Err("invalid bus P/Q TCRP specification");
                }
                self.has_pqsoft = true;
            } else if self.has_pqsoft {
                unsafe { opf::set_bus_pq_soft(grid_ptr, std::ptr::null()) };
                self.has_pqsoft = false;
            }
        } else {
            if self.has_tsoft {
                unsafe { opf::set_thermal_soft(grid_ptr, std::ptr::null()) };
                self.has_tsoft = false;
            }
            if self.has_vsoft {
                unsafe { opf::set_voltage_soft(grid_ptr, std::ptr::null()) };
                self.has_vsoft = false;
            }
            if self.has_pqsoft {
                unsafe { opf::set_bus_pq_soft(grid_ptr, std::ptr::null()) };
                self.has_pqsoft = false;
            }
        }

        Ok((want_th, want_v, want_pq))
    }

    fn init_state_buffers(
        &mut self,
        parent: &BatchOpfSolver,
        period: &PeriodInput<'_>,
        gen_io: &mut [[f64; 4]],
        thermal_io: &mut [[f64; 2]],
        hvdc_io: &mut [[f64; 6]],
        ang_io: &mut [[f64; 3]],
    ) {
        for (rk, &orig) in parent.order.iter().enumerate() {
            self.load_r[rk] = period.load[orig];
        }
        if let Some(ib) = period.init_bus {
            for (rk, &orig) in parent.order.iter().enumerate() {
                self.bus_r[rk] = ib[orig];
            }
        } else {
            for (rk, &orig) in parent.order.iter().enumerate() {
                let b = match period.buses {
                    Some(bs) => bs[orig],
                    None => parent.base_buses_r[rk],
                };
                let vm = if b[2].is_finite() && b[3].is_finite() {
                    (0.5 * (b[2] + b[3])).clamp(0.95, 1.05)
                } else {
                    1.0
                };
                let va = if b[4] == b[5] && b[4].is_finite() { b[4] } else { 0.0 };
                self.bus_r[rk] = [vm, va, -0.5, 0.0, 0.0, 0.0];
            }
        }

        if let Some(ig) = period.init_gen {
            gen_io.copy_from_slice(ig);
        } else {
            for gi in 0..parent.g {
                let g_row = match period.gens {
                    Some(gs) => gs[gi],
                    None => parent.base_gens_r[gi],
                };
                gen_io[gi] = [
                    midpoint_bound(g_row[1], g_row[2]),
                    midpoint_bound(g_row[3], g_row[4]),
                    0.0,
                    0.0,
                ];
            }
        }

        if let Some(ith) = period.init_thermal {
            thermal_io.copy_from_slice(ith);
        } else {
            thermal_io.fill([0.0; 2]);
        }

        if parent.n_dc > 0 {
            if let Some(ih) = period.init_hvdc {
                hvdc_io.copy_from_slice(ih);
            } else {
                for d in 0..parent.n_dc {
                    let p = match period.hvdc {
                        Some(hs) => hs[d].to_raw().1,
                        None => parent.base_hvdc_params[d],
                    };
                    hvdc_io[d] = [
                        midpoint_bound(p[0], p[1]),
                        midpoint_bound(p[2], p[3]),
                        midpoint_bound(p[4], p[5]),
                        0.0,
                        0.0,
                        0.0,
                    ];
                }
            }
        }

        if let Some(al) = period.angle_limits {
            ang_io.copy_from_slice(al);
        }
    }

    fn solve_period(
        &mut self,
        parent: &BatchOpfSolver,
        period: &PeriodInput<'_>,
        default_opts: &OpfOptions,
        auto_recovery: bool,
        deadline: Option<std::time::Instant>,
    ) -> Result<PeriodOutput, &'static str> {
        let opts = period.opts.unwrap_or(*default_opts);
        let (want_th, want_v, want_pq) = self.apply_period_params(parent, period)?;

        let mut gen_io = vec![[0.0; 4]; parent.g];
        let mut thermal_io = vec![[0.0; 2]; parent.m];
        let mut hvdc_io = vec![[0.0; 6]; parent.n_dc];
        let mut ang_io = if period.angle_limits.is_some() {
            vec![[0.0; 3]; parent.m]
        } else {
            Vec::new()
        };

        self.init_state_buffers(
            parent,
            period,
            &mut gen_io,
            &mut thermal_io,
            &mut hvdc_io,
            &mut ang_io,
        );

        let save_for_rec = auto_recovery && !opts.recovery;
        let (gen_init, th_init, hvdc_init, ang_init) = if save_for_rec {
            self.bus_r_init.clear();
            self.bus_r_init.extend_from_slice(&self.bus_r);
            (
                gen_io.clone(),
                thermal_io.clone(),
                hvdc_io.clone(),
                ang_io.clone(),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        let trace_len = opts.max_steps + 1;
        if self.trace.len() < trace_len {
            self.trace.resize(trace_len, f64::NAN);
        } else {
            self.trace[..trace_len].fill(f64::NAN);
        }

        let grid_ptr: *mut opf::Grid = &mut *self.grid;
        let lim_ptr = if ang_io.is_empty() {
            std::ptr::null_mut()
        } else {
            ang_io.as_mut_ptr()
        };
        let hvdc_ptr = if hvdc_io.is_empty() {
            std::ptr::null_mut()
        } else {
            hvdc_io.as_mut_ptr()
        };

        let mut iters = unsafe {
            opf::solve_ext_with_deadline(
                grid_ptr,
                self.load_r.as_ptr(),
                self.bus_r.as_mut_ptr(),
                gen_io.as_mut_ptr(),
                thermal_io.as_mut_ptr(),
                opts.max_steps,
                opts.damping,
                opts.tol,
                opts.push,
                self.trace.as_mut_ptr(),
                lim_ptr,
                if opts.recovery { 1 } else { 0 },
                hvdc_ptr,
                deadline,
            )
        };

        let last_finite_err = |tr: &[f64]| -> f64 {
            tr.iter()
                .rev()
                .copied()
                .find(|v| v.is_finite())
                .unwrap_or(f64::INFINITY)
        };
        let mut final_err = last_finite_err(&self.trace[..trace_len]);

        let deadline_hit = deadline.map_or(false, |dl| std::time::Instant::now() >= dl);
        if iters < 0 && save_for_rec && !deadline_hit {
            let cold_err = final_err;
            let cold_bus = self.bus_r.clone();
            let cold_gen = gen_io.clone();
            let cold_th = thermal_io.clone();
            let cold_hvdc = hvdc_io.clone();
            let cold_ang = ang_io.clone();

            self.bus_r.copy_from_slice(&self.bus_r_init);
            gen_io.copy_from_slice(&gen_init);
            thermal_io.copy_from_slice(&th_init);
            hvdc_io.copy_from_slice(&hvdc_init);
            ang_io.copy_from_slice(&ang_init);
            self.trace[..trace_len].fill(f64::NAN);
            iters = unsafe {
                opf::solve_ext_with_deadline(
                    grid_ptr,
                    self.load_r.as_ptr(),
                    self.bus_r.as_mut_ptr(),
                    gen_io.as_mut_ptr(),
                    thermal_io.as_mut_ptr(),
                    opts.max_steps,
                    opts.damping,
                    opts.tol,
                    opts.push.max(0.2),
                    self.trace.as_mut_ptr(),
                    lim_ptr,
                    1,
                    hvdc_ptr,
                    deadline,
                )
            };
            let rec_err = last_finite_err(&self.trace[..trace_len]);
            if iters < 0 && cold_err.is_finite() && (!rec_err.is_finite() || cold_err < rec_err) {
                self.bus_r.copy_from_slice(&cold_bus);
                gen_io.copy_from_slice(&cold_gen);
                thermal_io.copy_from_slice(&cold_th);
                hvdc_io.copy_from_slice(&cold_hvdc);
                ang_io.copy_from_slice(&cold_ang);
                final_err = cold_err;
            } else {
                final_err = rec_err;
            }
        }

        let mut bus_out = vec![[0.0; 6]; parent.n];
        for orig in 0..parent.n {
            bus_out[orig] = self.bus_r[parent.rank[orig]];
        }

        let angle_dual = if ang_io.is_empty() {
            Vec::new()
        } else {
            ang_io.iter().map(|r| r[2]).collect()
        };

        let hvdc_aux = if parent.n_dc > 0 {
            let mut out = vec![[0.0; 8]; parent.n_dc];
            unsafe {
                opf::get_hvdc_aux(grid_ptr, out.as_mut_ptr());
            }
            out
        } else {
            Vec::new()
        };

        let thermal_slacks = if want_th {
            let mut out = vec![[0.0; 4]; parent.m];
            unsafe {
                opf::get_thermal_slacks(grid_ptr, out.as_mut_ptr());
            }
            out
        } else {
            Vec::new()
        };

        let voltage_slacks = if want_v {
            self.vslacks_r.resize(parent.n, [0.0; 10]);
            unsafe {
                opf::get_voltage_slacks(grid_ptr, self.vslacks_r.as_mut_ptr());
            }
            (0..parent.n)
                .map(|orig| self.vslacks_r[parent.rank[orig]])
                .collect()
        } else {
            Vec::new()
        };

        let bus_pq_slacks = if want_pq {
            self.pqslacks_r.resize(parent.n, [0.0; 16]);
            unsafe {
                opf::get_bus_pq_slacks(grid_ptr, self.pqslacks_r.as_mut_ptr());
            }
            (0..parent.n)
                .map(|orig| self.pqslacks_r[parent.rank[orig]])
                .collect()
        } else {
            Vec::new()
        };

        Ok(PeriodOutput {
            iters,
            converged: iters >= 0,
            final_err,
            bus: bus_out,
            gen: gen_io,
            thermal: thermal_io,
            angle_dual,
            hvdc: hvdc_io,
            hvdc_aux,
            thermal_slacks,
            voltage_slacks,
            bus_pq_slacks,
        })
    }
}

impl BatchOpfSolver {
    /// Construct a reusable batch AC-OPF solver from original (unranked) AC network tables.
    pub fn new(
        ends: &[[usize; 2]],
        buses: &[[f64; 6]],
        lines: &[[f64; 9]],
        gens: &[[f64; 7]],
    ) -> Result<Self, &'static str> {
        Self::new_with_hvdc(ends, buses, lines, gens, &[])
    }

    /// Construct a reusable batch AC-OPF solver with optional native HVDC links.
    ///
    /// Performs connectivity check, FIFO-bucketed min-fill ordering, and supernodal
    /// `SymbolicPlan` construction ONCE for all subsequent multi-period batches.
    pub fn new_with_hvdc(
        ends: &[[usize; 2]],
        buses: &[[f64; 6]],
        lines: &[[f64; 9]],
        gens: &[[f64; 7]],
        hvdc: &[HvdcSpec],
    ) -> Result<Self, &'static str> {
        let n = buses.len();
        let m = lines.len();
        let g = gens.len();
        let n_dc = hvdc.len();
        if n <= 1 || m == 0 || g == 0 || ends.len() != m {
            return Err("invalid grid dimensions");
        }
        let mut all_edges: Vec<[usize; 2]> = Vec::with_capacity(m + n_dc);
        all_edges.extend_from_slice(ends);
        for h in hvdc {
            if h.fr_bus >= n || h.to_bus >= n || h.fr_bus == h.to_bus {
                return Err("invalid HVDC bus endpoints");
            }
            all_edges.push([h.fr_bus, h.to_bus]);
        }
        if connected_components(n, &all_edges) != 1 {
            return Err("disconnected network");
        }
        let rank = fast_min_fill_and_postorder(n, &all_edges);
        let mut order = vec![0usize; n];
        for (orig, &rk) in rank.iter().enumerate() {
            order[rk] = orig;
        }
        let ends_r: Vec<[usize; 2]> = ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let base_buses_r: Vec<[f64; 6]> = order.iter().map(|&orig| buses[orig]).collect();
        let mut base_gens_r = Vec::with_capacity(g);
        for row in gens {
            let b_orig = row[0] as usize;
            if row[0] < 0.0 || b_orig >= n {
                return Err("invalid generator bus index");
            }
            let mut out = *row;
            out[0] = rank[b_orig] as f64;
            base_gens_r.push(out);
        }
        let mut base_hvdc_ends_r = Vec::with_capacity(n_dc);
        let mut base_hvdc_params = Vec::with_capacity(n_dc);
        for &h in hvdc {
            let (_, p) = h.to_raw();
            base_hvdc_ends_r.push([rank[h.fr_bus], rank[h.to_bus]]);
            base_hvdc_params.push(p);
        }

        // Validate base parameters via a quick topology build + parameter check.
        let topo = SharedGridTopology::new(n, &ends_r, &base_hvdc_ends_r)?;
        for b in &base_buses_r {
            if !b[0].is_finite()
                || !b[1].is_finite()
                || !b[2].is_finite()
                || !b[3].is_finite()
                || b[2] > b[3]
                || b[4].is_nan()
                || b[5].is_nan()
                || b[4] > b[5]
            {
                return Err("invalid bus parameters");
            }
        }
        for l in lines {
            if !l[0..8].iter().all(|v| v.is_finite()) || l[8].is_nan() {
                return Err("invalid line parameters");
            }
        }
        for row in &base_gens_r {
            if !row.iter().all(|v| v.is_finite())
                || row[1] > row[2]
                || row[3] > row[4]
                || row[5] < 0.0
            {
                return Err("invalid generator parameters");
            }
        }

        Ok(Self {
            topo,
            n,
            m,
            g,
            n_dc,
            rank,
            order,
            base_buses_r,
            base_lines_orig: lines.to_vec(),
            base_gens_r,
            base_hvdc_ends_r,
            base_hvdc_params,
        })
    }

    /// Return the immutable `Arc<SymbolicPlan>` shared across all periods in this batch solver.
    pub fn shared_symbolic_plan(&self) -> Arc<SymbolicPlan> {
        Arc::clone(&self.topo.sym)
    }

    pub fn rank(&self) -> &[usize] {
        &self.rank
    }

    pub fn order(&self) -> &[usize] {
        &self.order
    }

    pub fn num_buses(&self) -> usize {
        self.n
    }

    pub fn num_branches(&self) -> usize {
        self.m
    }

    pub fn num_gens(&self) -> usize {
        self.g
    }

    pub fn num_hvdc(&self) -> usize {
        self.n_dc
    }

    fn validate_periods(&self, periods: &[PeriodInput<'_>]) -> Result<(), &'static str> {
        for p in periods {
            if p.load.len() != self.n {
                return Err("period load dimension mismatch");
            }
            if let Some(b) = p.buses {
                if b.len() != self.n {
                    return Err("period bus table dimension mismatch");
                }
            }
            if let Some(s) = p.bus_shunts {
                if s.len() != self.n {
                    return Err("period bus shunt dimension mismatch");
                }
            }
            if let Some(l) = p.lines {
                if l.len() != self.m {
                    return Err("period line table dimension mismatch");
                }
            }
            if let Some(g) = p.gens {
                if g.len() != self.g {
                    return Err("period generator table dimension mismatch");
                }
            }
            if let Some(h) = p.hvdc {
                if h.len() != self.n_dc {
                    return Err("period HVDC count mismatch");
                }
            }
            if let Some(al) = p.angle_limits {
                if al.len() != self.m {
                    return Err("period angle limits length mismatch");
                }
            }
            if let Some(ib) = p.init_bus {
                if ib.len() != self.n {
                    return Err("period init_bus dimension mismatch");
                }
            }
            if let Some(ig) = p.init_gen {
                if ig.len() != self.g {
                    return Err("period init_gen dimension mismatch");
                }
            }
            if let Some(ith) = p.init_thermal {
                if ith.len() != self.m {
                    return Err("period init_thermal dimension mismatch");
                }
            }
            if let Some(ih) = p.init_hvdc {
                if ih.len() != self.n_dc {
                    return Err("period init_hvdc dimension mismatch");
                }
            }
        }
        Ok(())
    }

    fn solve_batch_impl(
        &self,
        periods: &[PeriodInput<'_>],
        opts: &OpfOptions,
        auto_recovery: bool,
        deadline: Option<std::time::Instant>,
    ) -> Result<Vec<PeriodOutput>, &'static str> {
        if periods.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_periods(periods)?;

        if periods.len() == 1 {
            // Single-period batch: keep inner Grid pinned to 1 thread to honor callers'
            // single-thread/RAM bounds and avoid Windows multi-threaded supernodal
            // stack/pool faults on 20k+ bus grids.
            let mut worker = PeriodWorker::new(self, Some(1))?;
            return Ok(vec![worker.solve_period(
                self,
                &periods[0],
                opts,
                auto_recovery,
                deadline,
            )?]);
        }

        // Multi-period parallel batch: pin each Rayon worker's inner Grid to 1 thread
        // (zero GLOBAL_POOL mutex contention, zero subtree/spill memory overhead, and
        // full per-worker workspace reuse across all T periods).
        periods
            .par_iter()
            .map_init(
                || PeriodWorker::new(self, Some(1)),
                |worker_res, period| {
                    let worker = match worker_res.as_mut() {
                        Ok(w) => w,
                        Err(e) => return Err(*e),
                    };
                    worker.solve_period(self, period, opts, auto_recovery, deadline)
                },
            )
            .collect()
    }

    /// Solve all `T` periods in parallel via `rayon`, sharing the single `Arc<SymbolicPlan>`
    /// and reusing one numeric workspace per worker thread.
    pub fn solve_batch(
        &self,
        periods: &[PeriodInput<'_>],
        opts: &OpfOptions,
    ) -> Result<Vec<PeriodOutput>, &'static str> {
        self.solve_batch_impl(periods, opts, false, None)
    }

    /// Like `solve_batch`, with automatic monotone-recovery fallback for any period whose
    /// cold/warm Newton-Mehrotra solve fails to converge.
    pub fn solve_batch_with_recovery(
        &self,
        periods: &[PeriodInput<'_>],
        opts: &OpfOptions,
    ) -> Result<Vec<PeriodOutput>, &'static str> {
        self.solve_batch_impl(periods, opts, true, None)
    }

    /// Solve all `T` periods in parallel using a dedicated `rayon` pool capped to `num_threads`
    /// workers (useful for pinning to physical cores to bound peak RAM on 20k+ bus grids).
    pub fn solve_batch_with_threads(
        &self,
        periods: &[PeriodInput<'_>],
        opts: &OpfOptions,
        num_threads: usize,
        auto_recovery: bool,
    ) -> Result<Vec<PeriodOutput>, &'static str> {
        self.solve_batch_with_threads_and_deadline(periods, opts, num_threads, auto_recovery, None)
    }

    /// Like `solve_batch_with_threads`, enforcing an optional wall-clock `deadline` inside every
    /// period's IPM iteration loop.
    pub fn solve_batch_with_threads_and_deadline(
        &self,
        periods: &[PeriodInput<'_>],
        opts: &OpfOptions,
        num_threads: usize,
        auto_recovery: bool,
        deadline: Option<std::time::Instant>,
    ) -> Result<Vec<PeriodOutput>, &'static str> {
        if periods.is_empty() {
            return Ok(Vec::new());
        }
        let nw = if num_threads == 0 {
            0
        } else {
            num_threads.max(1).min(periods.len())
        };
        if nw == 1 {
            self.validate_periods(periods)?;
            let mut worker = PeriodWorker::new(self, Some(1))?;
            let mut out = Vec::with_capacity(periods.len());
            for p in periods {
                out.push(worker.solve_period(self, p, opts, auto_recovery, deadline)?);
            }
            return Ok(out);
        }
        if nw == 0 {
            return self.solve_batch_impl(periods, opts, auto_recovery, deadline);
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nw)
            .build()
            .map_err(|_| "failed to build rayon thread pool")?;
        pool.install(|| self.solve_batch_impl(periods, opts, auto_recovery, deadline))
    }
}

/// One-shot multi-period parallel AC-OPF solver (`rayon`).
///
/// Builds the min-fill bus ordering and supernodal `SymbolicPlan` ONCE and solves all `T`
/// periods in parallel with per-period loads, bus shunts/bounds, branch admittances/rates,
/// generator bounds/costs, HVDC bounds, elastic TCRP slacks, angle limits, and warm starts.
pub fn solve_periods_batch(
    ends: &[[usize; 2]],
    buses: &[[f64; 6]],
    lines: &[[f64; 9]],
    gens: &[[f64; 7]],
    hvdc: &[HvdcSpec],
    periods: &[PeriodInput<'_>],
    opts: &OpfOptions,
) -> Result<Vec<PeriodOutput>, &'static str> {
    let solver = BatchOpfSolver::new_with_hvdc(ends, buses, lines, gens, hvdc)?;
    solver.solve_batch(periods, opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{audit_ac_opf, audit_ac_opf_ext, BranchAdmittance, OpfSolver};

    fn make_synthetic_grid(
        rows: usize,
        cols: usize,
    ) -> (
        Vec<[usize; 2]>,
        Vec<[f64; 6]>,
        Vec<[f64; 9]>,
        Vec<[f64; 8]>,
        Vec<[f64; 7]>,
        f64,
        Vec<[f64; 2]>,
        Vec<[f64; 2]>,
    ) {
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

        let mut push_branch =
            |u: usize, v: usize, r: f64, x: f64, b: f64, tap: f64, shift: f64, rate: f64| {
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
        (
            ends,
            buses,
            lines,
            gens_raw,
            gens_scaled,
            cost_scale,
            load,
            angle_bounds,
        )
    }

    #[test]
    fn test_batch_multi_period_parity_overrides_and_isolation() {
        // 3-bus AC + HVDC network across T=12 periods exercising:
        // varying loads, bus shunts, branch admittances (tap/shift), gen bounds/costs,
        // HVDC bounds, elastic thermal & bus P/Q slacks (interleaved with hard periods
        // to prove zero state leakage across reused worker workspaces), and warm starts.
        let ends = vec![[0, 1], [1, 2], [0, 2]];
        let y_base = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let lines_base = vec![
            y_base.to_line_row(0.65 * 0.65),
            y_base.to_line_row(0.65 * 0.65),
            y_base.to_line_row(0.65 * 0.65),
        ];
        let buses_base = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let cost_scale = 2000.0;
        let gens_raw_base = vec![
            [0.0, 0.0, 2.0, -1.0, 1.0, 50.0, 600.0, 0.0],
            [1.0, 0.0, 2.0, -1.0, 1.0, 180.0, 2200.0, 0.0],
        ];
        let gens_scaled_base: Vec<[f64; 7]> = gens_raw_base
            .iter()
            .map(|r| [r[0], r[1], r[2], r[3], r[4], r[5] / cost_scale, r[6] / cost_scale])
            .collect();
        let hvdc_base = vec![HvdcSpec::c3_lossless(0, 2, 0.45, -0.35, 0.35, -0.35, 0.35)];
        let ang_bounds = vec![[-1.0, 1.0]; 3];
        let ang_limits: Vec<[f64; 3]> = ang_bounds.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();

        let t_count = 12usize;
        let mut p_loads = Vec::with_capacity(t_count);
        let mut p_shunts = Vec::with_capacity(t_count);
        let mut p_lines = Vec::with_capacity(t_count);
        let mut p_gens_raw = Vec::with_capacity(t_count);
        let mut p_gens_sc = Vec::with_capacity(t_count);
        let mut p_hvdc = Vec::with_capacity(t_count);
        let mut p_soft: Vec<Option<SoftTcrpConfig>> = Vec::with_capacity(t_count);

        for t in 0..t_count {
            let scale = 0.75 + 0.06 * (t as f64);
            let mut ld = vec![[0.0, 0.0], [0.15 * scale, 0.04 * scale], [0.95 * scale, 0.22 * scale]];
            // Period 5 & 9: deliberate deficit requiring elastic bus P/Q slack
            if t == 5 || t == 9 {
                ld[2] = [1.75, 0.45];
            }
            p_loads.push(ld);

            let bs2 = 0.02 * ((t % 4) as f64);
            p_shunts.push(vec![[0.0, 0.0], [0.0, bs2 * 0.5], [0.0, bs2]]);

            let tap = 0.98 + 0.01 * ((t % 5) as f64);
            let shift = 0.01 * ((t % 3) as f64 - 1.0);
            let y_t = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, tap, shift);
            let rate = if t == 3 || t == 7 { 0.30 } else { 0.70 };
            p_lines.push(vec![
                y_t.to_line_row(rate * rate),
                y_t.to_line_row(rate * rate),
                y_t.to_line_row(rate * rate),
            ]);

            let mut gr = gens_raw_base.clone();
            if t == 5 || t == 9 {
                gr[0][2] = 0.6;
                gr[1][2] = 0.5;
            } else {
                gr[1][6] = 1800.0 + 100.0 * (t as f64);
            }
            let gs: Vec<[f64; 7]> = gr
                .iter()
                .map(|r| [r[0], r[1], r[2], r[3], r[4], r[5] / cost_scale, r[6] / cost_scale])
                .collect();
            p_gens_raw.push(gr);
            p_gens_sc.push(gs);

            let pdc_ub = 0.30 + 0.04 * ((t % 5) as f64);
            p_hvdc.push(vec![HvdcSpec::c3_lossless(
                0, 2, pdc_ub, -0.35, 0.35, -0.35, 0.35,
            )]);

            let soft = if t == 3 || t == 7 {
                Some(SoftTcrpConfig {
                    thermal: Some(vec![[0.25, 5000.0 * 100.0 / cost_scale, 50000.0 * 100.0 / cost_scale]; 3]),
                    voltage: None,
                    bus_pq: None,
                })
            } else if t == 5 || t == 9 {
                let cp_s = 100_000.0 / cost_scale;
                let cq_s = 80_000.0 / cost_scale;
                Some(SoftTcrpConfig {
                    thermal: None,
                    voltage: None,
                    bus_pq: Some(vec![[0.0, cp_s, cp_s, 0.0, cq_s, cq_s]; 3]),
                })
            } else {
                None
            };
            p_soft.push(soft);
        }

        let periods: Vec<PeriodInput<'_>> = (0..t_count)
            .map(|t| PeriodInput {
                load: &p_loads[t],
                buses: None,
                bus_shunts: if t % 2 == 0 { Some(&p_shunts[t]) } else { None },
                lines: Some(&p_lines[t]),
                gens: Some(&p_gens_sc[t]),
                hvdc: Some(&p_hvdc[t]),
                soft_tcrp: p_soft[t].as_ref(),
                angle_limits: Some(&ang_limits),
                init_bus: None,
                init_gen: None,
                init_thermal: None,
                init_hvdc: None,
                opts: None,
            })
            .collect();

        let opts = OpfOptions {
            tol: 1e-8,
            ..OpfOptions::default()
        };
        let outs = solve_periods_batch(
            &ends,
            &buses_base,
            &lines_base,
            &gens_scaled_base,
            &hvdc_base,
            &periods,
            &opts,
        )
        .unwrap();
        assert_eq!(outs.len(), t_count);

        for t in 0..t_count {
            let out = &outs[t];
            assert!(out.converged, "period {t} failed: iters={}", out.iters);
            let mut buses_t = buses_base.clone();
            if t % 2 == 0 {
                for i in 0..3 {
                    buses_t[i][0] = p_shunts[t][i][0];
                    buses_t[i][1] = p_shunts[t][i][1];
                }
            }
            let (de, dp) = p_hvdc[t][0].to_raw();
            let th_tcrp = p_soft[t].as_ref().and_then(|s| s.thermal.as_deref());
            let pq_tcrp = p_soft[t].as_ref().and_then(|s| s.bus_pq.as_deref());
            let th_sl = if th_tcrp.is_some() { Some(out.thermal_slacks.as_slice()) } else { None };
            let pq_sl = if pq_tcrp.is_some() { Some(out.bus_pq_slacks.as_slice()) } else { None };
            let rep = audit_ac_opf_ext(
                &ends,
                &buses_t,
                &p_lines[t],
                &ang_bounds,
                &p_gens_raw[t],
                cost_scale,
                &p_loads[t],
                &out.bus,
                &out.gen,
                &out.thermal,
                &out.angle_dual,
                th_tcrp,
                th_sl,
                None,
                None,
                pq_tcrp,
                pq_sl,
                Some(&[de]),
                Some(&[dp]),
                Some(&out.hvdc),
                Some(&out.hvdc_aux),
                1e-6,
            );
            assert!(rep.ok, "period {t} KKT audit failed: {rep:?}");
            assert!(rep.pf <= 1e-8, "period {t} pf={:e}", rep.pf);

            // Parity check against independent fresh serial OpfSolver on same period
            let mut serial = OpfSolver::new_with_hvdc(
                &ends,
                &buses_t,
                &p_lines[t],
                &p_gens_sc[t],
                &p_hvdc[t],
            )
            .unwrap();
            if let Some(cfg) = &p_soft[t] {
                serial.set_soft_tcrp(cfg).unwrap();
            }
            let mut s_bus = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; 3];
            let mut s_gen = vec![[0.5, 0.0, 0.0, 0.0]; 2];
            let mut s_th = vec![[0.0; 2]; 3];
            let mut s_ang = ang_limits.clone();
            let mut s_hvdc = vec![[0.0; 6]; 1];
            let s_it = serial
                .solve_with_hvdc(
                    &p_loads[t],
                    &mut s_bus,
                    &mut s_gen,
                    &mut s_th,
                    Some(&mut s_ang),
                    Some(&mut s_hvdc),
                    &opts,
                )
                .unwrap();
            assert!(s_it >= 0);
            for i in 0..3 {
                assert!(
                    (out.bus[i][0] - s_bus[i][0]).abs() < 1e-7,
                    "period {t} vm[{i}] mismatch: {} vs {}",
                    out.bus[i][0],
                    s_bus[i][0]
                );
                assert!(
                    (out.bus[i][1] - s_bus[i][1]).abs() < 1e-7,
                    "period {t} va[{i}] mismatch"
                );
            }
            for gi in 0..2 {
                assert!(
                    (out.gen[gi][0] - s_gen[gi][0]).abs() < 1e-7,
                    "period {t} pg[{gi}] mismatch"
                );
            }
        }

        // Warm-start batch reuse check: re-solve using previous outputs as warm start
        let batch_solver = BatchOpfSolver::new_with_hvdc(
            &ends,
            &buses_base,
            &lines_base,
            &gens_scaled_base,
            &hvdc_base,
        )
        .unwrap();
        let warm_periods: Vec<PeriodInput<'_>> = (0..t_count)
            .map(|t| PeriodInput {
                load: &p_loads[t],
                buses: None,
                bus_shunts: if t % 2 == 0 { Some(&p_shunts[t]) } else { None },
                lines: Some(&p_lines[t]),
                gens: Some(&p_gens_sc[t]),
                hvdc: Some(&p_hvdc[t]),
                soft_tcrp: p_soft[t].as_ref(),
                angle_limits: Some(&ang_limits),
                init_bus: Some(&outs[t].bus),
                init_gen: Some(&outs[t].gen),
                init_thermal: Some(&outs[t].thermal),
                init_hvdc: Some(&outs[t].hvdc),
                opts: Some(OpfOptions {
                    tol: 1e-8,
                    push: 1e-3,
                    ..OpfOptions::default()
                }),
            })
            .collect();
        let warm_outs = batch_solver.solve_batch_with_recovery(&warm_periods, &opts).unwrap();
        for t in 0..t_count {
            assert!(warm_outs[t].converged, "warm period {t} failed");
            assert!(
                warm_outs[t].iters <= outs[t].iters,
                "warm start period {t} did not save/match iters: {} vs {}",
                warm_outs[t].iters,
                outs[t].iters
            );
        }
    }

    #[test]
    fn test_inplace_updates_zero_symbolic_rebuild() {
        let ends = vec![[0, 1], [1, 2], [0, 2]];
        let y0 = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let lines0 = vec![y0.to_line_row(1.0); 3];
        let buses0 = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let gens0 = vec![
            [0.0, 0.0, 2.0, -1.0, 1.0, 0.05, 0.5],
            [1.0, 0.0, 2.0, -1.0, 1.0, 0.10, 1.0],
        ];
        let hvdc0 = vec![HvdcSpec::c3_lossless(0, 2, 0.4, -0.3, 0.3, -0.3, 0.3)];

        let mut solver = OpfSolver::new_with_hvdc(&ends, &buses0, &lines0, &gens0, &hvdc0).unwrap();
        let sym_before = solver.shared_symbolic_plan();

        // Update shunts, lines, gens, HVDC params (same endpoints), and thread count in-place
        let shunts1 = vec![[0.0, 0.0], [0.001, 0.03], [0.0, 0.05]];
        let y1 = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.02, 0.02);
        let lines1 = vec![y1.to_line_row(0.81); 3];
        let gens1 = vec![
            [0.0, 0.0, 1.5, -0.8, 0.8, 0.06, 0.6],
            [1.0, 0.0, 1.5, -0.8, 0.8, 0.12, 1.2],
        ];
        let hvdc1 = vec![HvdcSpec::c3_lossless(0, 2, 0.25, -0.2, 0.2, -0.2, 0.2)];

        solver.update_bus_shunts(&shunts1).unwrap();
        solver.update_lines(&lines1).unwrap();
        solver.update_gens(&gens1).unwrap();
        solver.set_hvdc(&hvdc1).unwrap();
        solver.set_internal_threads(1);

        let sym_after = solver.shared_symbolic_plan();
        assert!(
            Arc::ptr_eq(&sym_before, &sym_after),
            "in-place updates must preserve the exact Arc<SymbolicPlan> with zero rebuild"
        );

        let load = vec![[0.0, 0.0], [0.2, 0.05], [1.0, 0.25]];
        let mut bus_a = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; 3];
        let mut gen_a = vec![[0.6, 0.1, 0.0, 0.0]; 2];
        let mut th_a = vec![[0.0; 2]; 3];
        let mut dc_a = vec![[0.1, 0.0, 0.0, 0.0, 0.0, 0.0]; 1];
        let opts = OpfOptions { tol: 1e-8, ..OpfOptions::default() };
        let it_a = solver
            .solve_with_hvdc(&load, &mut bus_a, &mut gen_a, &mut th_a, None, Some(&mut dc_a), &opts)
            .unwrap();
        assert!(it_a >= 0);

        // Compare with fresh solver built directly from updated tables
        let mut buses1 = buses0.clone();
        for i in 0..3 {
            buses1[i][0] = shunts1[i][0];
            buses1[i][1] = shunts1[i][1];
        }
        let mut fresh = OpfSolver::new_with_hvdc(&ends, &buses1, &lines1, &gens1, &hvdc1).unwrap();
        let mut bus_b = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; 3];
        let mut gen_b = vec![[0.6, 0.1, 0.0, 0.0]; 2];
        let mut th_b = vec![[0.0; 2]; 3];
        let mut dc_b = vec![[0.1, 0.0, 0.0, 0.0, 0.0, 0.0]; 1];
        let it_b = fresh
            .solve_with_hvdc(&load, &mut bus_b, &mut gen_b, &mut th_b, None, Some(&mut dc_b), &opts)
            .unwrap();
        assert!(it_b >= 0);
        for i in 0..3 {
            assert!((bus_a[i][0] - bus_b[i][0]).abs() < 1e-9);
            assert!((bus_a[i][1] - bus_b[i][1]).abs() < 1e-9);
        }
        assert!((dc_a[0][0] - dc_b[0][0]).abs() < 1e-9);
    }

    #[test]
    fn test_utility_scale_6k_batch_and_20k_single() {
        // 1. 6,084-bus x 4-period parallel batch AC-OPF with C3 <= 1e-8 P/Q closure
        let (ends6, buses6, lines6, gens_raw6, gens_sc6, cscale6, load6, ab6) =
            make_synthetic_grid(78, 78);
        let batch6 = BatchOpfSolver::new(&ends6, &buses6, &lines6, &gens_sc6).unwrap();
        let sym6 = batch6.shared_symbolic_plan();
        assert_eq!(sym6.n, 6084);
        assert!(sym6.max_deg < 130, "expected min-fill max_deg < 130, got {}", sym6.max_deg);

        let loads6: Vec<Vec<[f64; 2]>> = (0..4)
            .map(|t| {
                let s = 0.90 + 0.06 * (t as f64);
                load6.iter().map(|&[p, q]| [p * s, q * s]).collect()
            })
            .collect();
        let ang_lim6: Vec<[f64; 3]> = ab6.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
        let periods6: Vec<PeriodInput<'_>> = loads6
            .iter()
            .map(|ld| {
                let mut p = PeriodInput::from_load(ld);
                p.angle_limits = Some(&ang_lim6);
                p
            })
            .collect();
        let opts = OpfOptions {
            max_steps: 120,
            tol: 1e-8,
            ..OpfOptions::default()
        };
        let outs6 = batch6.solve_batch(&periods6, &opts).unwrap();
        assert_eq!(outs6.len(), 4);
        for (t, out) in outs6.iter().enumerate() {
            assert!(out.converged, "6k period {t} failed: {}", out.iters);
            let rep = audit_ac_opf(
                &ends6,
                &buses6,
                &lines6,
                &ab6,
                &gens_raw6,
                cscale6,
                &loads6[t],
                &out.bus,
                &out.gen,
                &out.thermal,
                &out.angle_dual,
                None,
                None,
                None,
                None,
                1e-6,
            );
            assert!(rep.ok, "6k period {t} audit failed: {rep:?}");
            assert!(rep.pf <= 1e-8, "6k period {t} pf={:e}", rep.pf);
        }

        // 2. 20,164-bus single-period AC-OPF converging cleanly to <= 1e-8 P/Q mismatch
        let (ends20, buses20, lines20, gens_raw20, gens_sc20, cscale20, load20, ab20) =
            make_synthetic_grid(142, 142);
        let mut solver20 = OpfSolver::new(&ends20, &buses20, &lines20, &gens_sc20).unwrap();
        let sym20 = solver20.shared_symbolic_plan();
        assert_eq!(sym20.n, 20164);
        let mut bus20 = vec![[1.0, 0.0, -0.6, 0.0, 0.0, 0.0]; 20164];
        let mut gen20 = vec![[0.6, 0.1, 0.0, 0.0]; gens_sc20.len()];
        let mut th20 = vec![[0.0; 2]; lines20.len()];
        let mut ang20: Vec<[f64; 3]> = ab20.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
        let it20 = solver20
            .solve(&load20, &mut bus20, &mut gen20, &mut th20, Some(&mut ang20), &opts)
            .unwrap();
        assert!(it20 >= 0, "20k AC-OPF failed: {it20}");
        let ad20: Vec<f64> = ang20.iter().map(|r| r[2]).collect();
        let rep20 = audit_ac_opf(
            &ends20,
            &buses20,
            &lines20,
            &ab20,
            &gens_raw20,
            cscale20,
            &load20,
            &bus20,
            &gen20,
            &th20,
            &ad20,
            None,
            None,
            None,
            None,
            1e-6,
        );
        assert!(rep20.ok, "20k audit failed: {rep20:?}");
        assert!(rep20.pf <= 1e-8, "20k pf={:e}", rep20.pf);
    }
}
