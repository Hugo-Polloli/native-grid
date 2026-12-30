//! `native-grid-core`: shared power-grid types, Tarjan bridge & connectivity checker,
//! immutable `Arc<SymbolicPlan>`, `native-opf 1.0.0` continuous AC-OPF solver with
//! 2-tier elastic TCRP slacks, and independent float64 KKT auditor.

pub mod audit;
pub mod batch;
pub mod opf;
pub mod pglib;
pub mod plan;
pub mod polish;
#[cfg(feature = "native-hsl")]
pub mod selected;
#[doc(hidden)]
pub mod simd;
pub mod topology;
pub mod types;

pub use audit::{audit_ac_opf, audit_ac_opf_ext, fb_scalar};
pub use batch::{solve_periods_batch, BatchOpfSolver, PeriodInput, PeriodOutput};
pub use opf::Grid as OpfGrid;
pub use plan::{fast_min_fill_and_postorder, Supernode, SymbolicPlan};
pub use topology::{
    connected_components, connected_components_masked, find_bridges, is_connected_without,
    new_bridges_created,
};
pub use types::{
    wrap_shift_rad, BranchAdmittance, BusPqChannelSpec, HvdcSpec, KktAuditReport, OpfOptions,
    SoftTcrpConfig, ThermalSoftSpec, VoltageSoftSpec, M, V, ZERO_M, ZERO_V,
};

/// Ergonomic safe Rust wrapper around `opf::Grid` for single-period AC-OPF
/// (hard, elastic TCRP thermal/voltage/bus-PQ, and native HVDC).
pub struct OpfSolver {
    ptr: *mut opf::Grid,
    n: usize,
    m: usize,
    g: usize,
    n_dc: usize,
    rank: Vec<usize>,
    order: Vec<usize>,
    load_r: Vec<[f64; 2]>,
    bus_r: Vec<[f64; 6]>,
    trace: Vec<f64>,
}

unsafe impl Send for OpfSolver {}

impl Drop for OpfSolver {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { opf::destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

impl OpfSolver {
    /// Construct a new single-period AC-OPF solver from original (unranked) network tables.
    ///
    /// - `ends`: `[m][2]` bus indices
    /// - `buses`: `[n][6]` `[gs, bs, vmin, vmax, amin, amax]`
    /// - `lines`: `[m][9]` `[Gff, Bff, Gft, Bft, Gtt, Btt, Gtf, Btf, rate_sq]`
    /// - `gens`: `[g][7]` `[bus_orig, pmin, pmax, qmin, qmax, c2_scaled, c1_scaled]`
    pub fn new(
        ends: &[[usize; 2]],
        buses: &[[f64; 6]],
        lines: &[[f64; 9]],
        gens: &[[f64; 7]],
    ) -> Result<Self, &'static str> {
        let n = buses.len();
        let m = lines.len();
        let g = gens.len();
        if n <= 1 || m == 0 || g == 0 || ends.len() != m {
            return Err("invalid grid dimensions");
        }
        if connected_components(n, ends) != 1 {
            return Err("disconnected network");
        }
        let rank = fast_min_fill_and_postorder(n, ends);
        let mut order = vec![0usize; n];
        for (orig, &rk) in rank.iter().enumerate() {
            order[rk] = orig;
        }
        let ends_r: Vec<[usize; 2]> = ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let buses_r: Vec<[f64; 6]> = order.iter().map(|&orig| buses[orig]).collect();
        let gens_r: Vec<[f64; 7]> = gens
            .iter()
            .map(|r| {
                let mut out = *r;
                out[0] = rank[r[0] as usize] as f64;
                out
            })
            .collect();
        let ptr = unsafe {
            opf::create(
                n,
                m,
                g,
                ends_r.as_ptr(),
                buses_r.as_ptr(),
                lines.as_ptr(),
                gens_r.as_ptr(),
            )
        };
        if ptr.is_null() {
            return Err("failed to initialize native OPF grid");
        }
        Ok(Self {
            ptr,
            n,
            m,
            g,
            n_dc: 0,
            rank,
            order,
            load_r: vec![[0.0; 2]; n],
            bus_r: vec![[0.0; 6]; n],
            trace: Vec::new(),
        })
    }

    /// Construct a new single-period AC-OPF solver with native HVDC links included in
    /// connectivity checking, min-fill bus ordering, and a SINGLE symbolic factorization
    /// (supports multi-island AC grids coupled by HVDC, provided each AC island has its
    /// own angle reference bus).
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
        if n <= 1 || m == 0 || g == 0 || ends.len() != m {
            return Err("invalid grid dimensions");
        }
        let mut all_edges: Vec<[usize; 2]> = Vec::with_capacity(m + hvdc.len());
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
        let buses_r: Vec<[f64; 6]> = order.iter().map(|&orig| buses[orig]).collect();
        let gens_r: Vec<[f64; 7]> = gens
            .iter()
            .map(|r| {
                let mut out = *r;
                out[0] = rank[r[0] as usize] as f64;
                out
            })
            .collect();
        let mut hvdc_ends_r = Vec::with_capacity(hvdc.len());
        let mut hvdc_params = Vec::with_capacity(hvdc.len());
        for &h in hvdc {
            let (_, p) = h.to_raw();
            hvdc_ends_r.push([rank[h.fr_bus], rank[h.to_bus]]);
            hvdc_params.push(p);
        }
        let grid = opf::Grid::create_with_hvdc_ranked(
            &ends_r,
            &buses_r,
            lines,
            &gens_r,
            &hvdc_ends_r,
            &hvdc_params,
            None,
        )?;
        Ok(Self {
            ptr: Box::into_raw(grid),
            n,
            m,
            g,
            n_dc: hvdc.len(),
            rank,
            order,
            load_r: vec![[0.0; 2]; n],
            bus_r: vec![[0.0; 6]; n],
            trace: Vec::new(),
        })
    }

    /// Update bus parameters `[gs, bs, vmin, vmax, amin, amax]` in-place (ORIGINAL bus order, zero symbolic rebuild).
    pub fn update_buses(&mut self, buses: &[[f64; 6]]) -> Result<(), &'static str> {
        if buses.len() != self.n {
            return Err("bus table dimension mismatch");
        }
        let buses_r: Vec<[f64; 6]> = self.order.iter().map(|&orig| buses[orig]).collect();
        unsafe { (*self.ptr).update_buses_ranked(&buses_r) }
    }

    /// Update bus shunts `[gs, bs]` in-place (ORIGINAL bus order, zero symbolic rebuild).
    pub fn update_bus_shunts(&mut self, shunts: &[[f64; 2]]) -> Result<(), &'static str> {
        if shunts.len() != self.n {
            return Err("bus shunt dimension mismatch");
        }
        let shunts_r: Vec<[f64; 2]> = self.order.iter().map(|&orig| shunts[orig]).collect();
        unsafe { (*self.ptr).update_bus_shunts_ranked(&shunts_r) }
    }

    /// Update branch admittances & thermal ratings in-place (ORIGINAL branch order, zero symbolic rebuild).
    pub fn update_lines(&mut self, lines: &[[f64; 9]]) -> Result<(), &'static str> {
        unsafe { (*self.ptr).update_lines_orig(lines) }
    }

    /// Replace the shared thermal bound by two hard constraints in per unit.
    /// A row [a_f, b_f, a_t, b_t] bounds |S|² at each end by a + b |V|².
    /// Positive b alone is a current rating. A zero pair means an unrated end.
    /// Keep the set of rated branches fixed. Pass None to restore the original bounds.
    pub fn set_terminal_limits(&mut self, rows: Option<&[[f64; 4]]>) -> Result<(), &'static str> {
        unsafe { (*self.ptr).set_terminal_limits_orig(rows) }
    }

    /// Update generator bounds & costs in-place (ORIGINAL bus index in column 0, zero symbolic rebuild).
    pub fn update_gens(&mut self, gens: &[[f64; 7]]) -> Result<(), &'static str> {
        if gens.len() != self.g {
            return Err("generator table dimension mismatch");
        }
        let mut gens_r = Vec::with_capacity(self.g);
        for row in gens {
            let b_orig = row[0] as usize;
            if row[0] < 0.0 || b_orig >= self.n {
                return Err("invalid generator bus index");
            }
            let mut out = *row;
            out[0] = self.rank[b_orig] as f64;
            gens_r.push(out);
        }
        unsafe { (*self.ptr).update_gens_ranked(&gens_r) }
    }

    /// Configure internal thread count without rebuilding `SymbolicPlan`.
    /// Set to `1` when calling `OpfSolver::solve` from an outer thread pool.
    pub fn set_internal_threads(&mut self, n_threads: usize) {
        unsafe { (*self.ptr).set_internal_threads(n_threads) }
    }

    pub fn num_hvdc(&self) -> usize {
        self.n_dc
    }

    /// Configure or clear native HVDC links (endpoints in ORIGINAL bus order).
    pub fn set_hvdc(&mut self, hvdc: &[HvdcSpec]) -> Result<(), &'static str> {
        if hvdc.is_empty() {
            let rc = unsafe { opf::set_hvdc(self.ptr, 0, std::ptr::null(), std::ptr::null()) };
            if rc != 0 {
                return Err("failed to clear HVDC links");
            }
            self.n_dc = 0;
            return Ok(());
        }
        let mut ends_r = Vec::with_capacity(hvdc.len());
        let mut params = Vec::with_capacity(hvdc.len());
        for &h in hvdc {
            if h.fr_bus >= self.n || h.to_bus >= self.n || h.fr_bus == h.to_bus {
                return Err("invalid HVDC bus endpoints");
            }
            let (_, p) = h.to_raw();
            ends_r.push([self.rank[h.fr_bus], self.rank[h.to_bus]]);
            params.push(p);
        }
        let rc = unsafe { opf::set_hvdc(self.ptr, hvdc.len(), ends_r.as_ptr(), params.as_ptr()) };
        if rc != 0 {
            return Err("invalid HVDC specification");
        }
        self.n_dc = hvdc.len();
        Ok(())
    }

    pub fn rank(&self) -> &[usize] {
        &self.rank
    }

    pub fn order(&self) -> &[usize] {
        &self.order
    }

    pub fn shared_symbolic_plan(&self) -> std::sync::Arc<SymbolicPlan> {
        unsafe { (*self.ptr).shared_symbolic_plan() }
    }

    /// Configure 2-tier elastic TCRP thermal and/or voltage slacks.
    pub fn set_soft_tcrp(&mut self, cfg: &SoftTcrpConfig) -> Result<(), &'static str> {
        let rc_th = match &cfg.thermal {
            Some(th) => {
                if th.len() != self.m {
                    return Err("thermal TCRP length mismatch");
                }
                unsafe { opf::set_thermal_soft(self.ptr, th.as_ptr()) }
            }
            None => unsafe { opf::set_thermal_soft(self.ptr, std::ptr::null()) },
        };
        if rc_th != 0 {
            return Err("invalid thermal TCRP specification");
        }
        let rc_v = match &cfg.voltage {
            Some(vs) => {
                if vs.len() != self.n {
                    return Err("voltage TCRP length mismatch");
                }
                let vs_r: Vec<[f64; 3]> = self.order.iter().map(|&orig| vs[orig]).collect();
                unsafe { opf::set_voltage_soft(self.ptr, vs_r.as_ptr()) }
            }
            None => unsafe { opf::set_voltage_soft(self.ptr, std::ptr::null()) },
        };
        if rc_v != 0 {
            return Err("invalid voltage TCRP specification");
        }
        let rc_pq = match &cfg.bus_pq {
            Some(pq) => {
                if pq.len() != self.n {
                    return Err("bus P/Q TCRP length mismatch");
                }
                let pq_r: Vec<[f64; 6]> = self.order.iter().map(|&orig| pq[orig]).collect();
                unsafe { opf::set_bus_pq_soft(self.ptr, pq_r.as_ptr()) }
            }
            None => unsafe { opf::set_bus_pq_soft(self.ptr, std::ptr::null()) },
        };
        if rc_pq != 0 {
            return Err("invalid bus P/Q TCRP specification");
        }
        Ok(())
    }

    /// Configure or clear per-bus elastic P/Q mismatch slacks (`[n][6]` in ORIGINAL bus order).
    pub fn set_bus_pq_soft(&mut self, bus_pq: Option<&[[f64; 6]]>) -> Result<(), &'static str> {
        let rc = match bus_pq {
            Some(pq) => {
                if pq.len() != self.n {
                    return Err("bus P/Q TCRP length mismatch");
                }
                let pq_r: Vec<[f64; 6]> = self.order.iter().map(|&orig| pq[orig]).collect();
                unsafe { opf::set_bus_pq_soft(self.ptr, pq_r.as_ptr()) }
            }
            None => unsafe { opf::set_bus_pq_soft(self.ptr, std::ptr::null()) },
        };
        if rc != 0 {
            return Err("invalid bus P/Q TCRP specification");
        }
        Ok(())
    }

    /// Solve AC-OPF from original-order inputs/initial point. Returns converged iteration count
    /// (`>= 0`) or negative code on non-convergence.
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &mut self,
        load_orig: &[[f64; 2]],
        bus_io: &mut [[f64; 6]],
        gen_io: &mut [[f64; 4]],
        thermal_io: &mut [[f64; 2]],
        angle_limits_io: Option<&mut [[f64; 3]]>,
        opts: &OpfOptions,
    ) -> Result<i32, &'static str> {
        self.solve_with_hvdc(load_orig, bus_io, gen_io, thermal_io, angle_limits_io, None, opts)
    }

    /// Solve AC-OPF with optional native HVDC primal/dual IO (`[n_dc][6]` = `[p_dc, q_fr, q_to, m_p, m_q_fr, m_q_to]`).
    /// An interrupted solve returns a negative count and may replace the
    /// buffers with its last iterate, including the original-order buses.
    /// A caller must independently verify a point before using it.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_hvdc(
        &mut self,
        load_orig: &[[f64; 2]],
        bus_io: &mut [[f64; 6]],
        gen_io: &mut [[f64; 4]],
        thermal_io: &mut [[f64; 2]],
        angle_limits_io: Option<&mut [[f64; 3]]>,
        hvdc_io: Option<&mut [[f64; 6]]>,
        opts: &OpfOptions,
    ) -> Result<i32, &'static str> {
        if load_orig.len() != self.n
            || bus_io.len() != self.n
            || gen_io.len() != self.g
            || thermal_io.len() != self.m
        {
            return Err("buffer dimension mismatch");
        }
        let hvdc_ptr = match hvdc_io {
            Some(h) => {
                if h.len() != self.n_dc {
                    return Err("HVDC buffer length mismatch");
                }
                if self.n_dc == 0 {
                    std::ptr::null_mut()
                } else {
                    h.as_mut_ptr()
                }
            }
            None => {
                if self.n_dc > 0 {
                    return Err("HVDC buffer required when HVDC links are configured");
                }
                std::ptr::null_mut()
            }
        };
        for (rk, &o) in self.order.iter().enumerate() {
            self.load_r[rk] = load_orig[o];
            self.bus_r[rk] = bus_io[o];
        }
        let trace_len = opts.max_steps + 1;
        if self.trace.len() < trace_len {
            self.trace.resize(trace_len, f64::NAN);
        } else {
            self.trace[..trace_len].fill(f64::NAN);
        }
        let lim_ptr = match angle_limits_io {
            Some(lim) => {
                if lim.len() != self.m {
                    return Err("angle limits length mismatch");
                }
                lim.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        let iters = unsafe {
            opf::solve_ext(
                self.ptr,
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
            )
        };
        // The low-level solver also writes generator and network duals on
        // non-convergence. Keep those arrays and the bus state on one iterate.
        // A negative code still denotes failure.
        for orig in 0..self.n {
            bus_io[orig] = self.bus_r[self.rank[orig]];
        }
        Ok(iters)
    }

    /// Read per-bus elastic P/Q slacks `[sp+1, sp+2, sp-1, sp-2, mp+1, mp+2, mp-1, mp-2, sq+1..mq-2]` in ORIGINAL bus order.
    pub fn get_bus_pq_slacks(&self) -> Vec<[f64; 16]> {
        let mut ranked = vec![[0.0; 16]; self.n];
        unsafe {
            opf::get_bus_pq_slacks(self.ptr, ranked.as_mut_ptr());
        }
        (0..self.n).map(|orig| ranked[self.rank[orig]]).collect()
    }

    /// Read per-HVDC auxiliary state `[p_fr, p_to, p_pos, p_neg, m_ppos, m_pneg, mu_sfr, mu_sto]`.
    pub fn get_hvdc_aux(&self) -> Vec<[f64; 8]> {
        let mut out = vec![[0.0; 8]; self.n_dc];
        if self.n_dc > 0 {
            unsafe {
                opf::get_hvdc_aux(self.ptr, out.as_mut_ptr());
            }
        }
        out
    }

    /// Read per-branch thermal slacks `[s1, s2, m1, m2]` in original branch order.
    pub fn get_thermal_slacks(&self) -> Vec<[f64; 4]> {
        let mut out = vec![[0.0; 4]; self.m];
        unsafe {
            opf::get_thermal_slacks(self.ptr, out.as_mut_ptr());
        }
        out
    }

    /// Read per-bus voltage slacks `[sL1, sL2, sU1, sU2, zL, zU, mL1, mL2, mU1, mU2]` in original bus order.
    pub fn get_voltage_slacks(&self) -> Vec<[f64; 10]> {
        let mut ranked = vec![[0.0; 10]; self.n];
        unsafe {
            opf::get_voltage_slacks(self.ptr, ranked.as_mut_ptr());
        }
        (0..self.n).map(|orig| ranked[self.rank[orig]]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tarjan_bridges_multigraph_and_new_bridges() {
        // 0--1 (parallel edges 0,1), 1--2 (bridge 2), 2--3--4--2 (triangle 3,4,5)
        let edges = vec![[0, 1], [0, 1], [1, 2], [2, 3], [3, 4], [4, 2]];
        assert_eq!(connected_components(5, &edges), 1);
        let b = find_bridges(5, &edges, None);
        assert_eq!(b, vec![false, false, true, false, false, false]);

        // Opening edge 0 (one of parallel 0--1) makes edge 1 a NEW bridge!
        let nb0 = new_bridges_created(5, &edges, &b, &[0]);
        assert_eq!(nb0, vec![1]);
        // Opening edge 3 (in triangle 2-3-4) makes edges 4 and 5 NEW bridges!
        let nb3 = new_bridges_created(5, &edges, &b, &[3]);
        assert_eq!(nb3, vec![4, 5]);
        assert!(!is_connected_without(5, &edges, 2));
        assert!(is_connected_without(5, &edges, 0));
    }

    #[test]
    fn test_3bus_hard_and_elastic_tcrp_ac_opf_and_audit() {
        // Classic 3-bus meshed AC-OPF test network (all lines identical)
        let ends = vec![[0, 1], [1, 2], [0, 2]];
        let y = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let rate_hard = 0.70_f64;
        let lines = vec![
            y.to_line_row(rate_hard * rate_hard),
            y.to_line_row(rate_hard * rate_hard),
            y.to_line_row(rate_hard * rate_hard),
        ];
        let buses = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],                // bus 0: slack
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let cost_scale = 2000.0;
        let gens_raw = vec![
            [0.0, 0.0, 2.0, -1.0, 1.0, 100.0, 1000.0, 0.0], // cheap gen at bus 0
            [1.0, 0.0, 2.0, -1.0, 1.0, 200.0, 2000.0, 0.0], // pricier gen at bus 1
        ];
        let gens_scaled: Vec<[f64; 7]> = gens_raw
            .iter()
            .map(|r| [r[0], r[1], r[2], r[3], r[4], r[5] / cost_scale, r[6] / cost_scale])
            .collect();
        let load = vec![[0.0, 0.0], [0.2, 0.05], [1.0, 0.25]];
        let bounds = vec![[-1.0, 1.0]; 3];

        // 1. Hard AC-OPF solve + independent KKT audit
        let mut solver = OpfSolver::new(&ends, &buses, &lines, &gens_scaled).unwrap();
        let sym = solver.shared_symbolic_plan();
        assert_eq!(sym.n, 3);
        assert!(sym.total_blocks >= 3);

        let limits = [[0.0, 0.49, 0.0, 0.0], [0.49, 0.0, 0.4, 0.1], [0.0, 0.0, 0.0, 0.49]];
        solver.set_terminal_limits(Some(&limits)).unwrap();
        assert!(solver.set_terminal_limits(Some(&limits[..2])).is_err());
        assert!(solver.set_terminal_limits(Some(&[[0.0; 4]; 3])).is_err());
        assert!(solver.update_lines(&lines).is_err());
        let mut modified = buses.clone();
        modified[0][0] = 0.001;
        solver.update_buses(&modified).unwrap();
        modified[2][2] = 0.92;
        assert!(solver.update_buses(&modified).is_err());
        solver.update_buses(&buses).unwrap();
        let mut bus0 = [[1.0, 0.0, -0.3, 0.0, 0.0, 0.0]; 3];
        let mut gen0 = [[0.6, 0.15, 0.0, 0.0]; 2];
        let mut prices = [[0.0; 2]; 3];
        let mut ang0 = [[-1.0, 1.0, 0.0]; 3];
        let result = solver
            .solve(&load, &mut bus0, &mut gen0, &mut prices, Some(&mut ang0), &OpfOptions::default())
            .unwrap();
        assert!(result >= 0);
        assert_eq!(prices[0][1], 0.0);
        assert_eq!(prices[2][0], 0.0);
        let angles = ang0.map(|row| row[2]);
        let checked = audit::audit_terminals(
            &ends, &buses, &lines, &limits, &bounds, &gens_raw, cost_scale,
            &load, &bus0, &gen0, &prices, &angles, 1e-5,
        );
        assert!(checked.ok, "terminal audit failed: {checked:?}");
        solver.set_terminal_limits(None).unwrap();
        solver.update_lines(&lines).unwrap();
        assert!(std::sync::Arc::ptr_eq(&sym, &solver.shared_symbolic_plan()));

        let mut bus_io = vec![[1.0, 0.0, -0.3, 0.0, 0.0, 0.0]; 3];
        let mut gen_io = vec![[0.6, 0.15, 0.0, 0.0]; 2];
        let mut th_io = vec![[0.0; 2]; 3];
        let mut ang_io: Vec<[f64; 3]> = bounds.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
        let iters = solver
            .solve(&load, &mut bus_io, &mut gen_io, &mut th_io, Some(&mut ang_io), &OpfOptions::default())
            .unwrap();
        assert!(iters >= 0, "hard 3-bus failed: {iters}");
        let ang_dual: Vec<f64> = ang_io.iter().map(|r| r[2]).collect();
        let rep = audit_ac_opf(
            &ends, &buses, &lines, &bounds, &gens_raw, cost_scale, &load,
            &bus_io, &gen_io, &th_io, &ang_dual, None, None, None, None, 1e-5,
        );
        assert!(rep.ok, "hard 3-bus KKT audit failed: {rep:?}");
        assert!(rep.kkt < 1e-6);

        // 2. Deliberately over-constrained thermal ratings -> hard infeasible, elastic TCRP converges!
        let tight_rate = 0.25_f64;
        let tight_lines = vec![
            y.to_line_row(tight_rate * tight_rate),
            y.to_line_row(tight_rate * tight_rate),
            y.to_line_row(tight_rate * tight_rate),
        ];
        let mut soft_solver = OpfSolver::new(&ends, &buses, &tight_lines, &gens_scaled).unwrap();
        let th_tcrp = vec![[0.20, 5000.0 * 100.0 / cost_scale, 50000.0 * 100.0 / cost_scale]; 3];
        soft_solver
            .set_soft_tcrp(&SoftTcrpConfig {
                thermal: Some(th_tcrp.clone()),
                voltage: None,
                ..Default::default()
            })
            .unwrap();
        let mut s_bus = vec![[1.0, 0.0, -0.3, 0.0, 0.0, 0.0]; 3];
        let mut s_gen = vec![[0.6, 0.15, 0.0, 0.0]; 2];
        let mut s_th = vec![[0.0; 2]; 3];
        let mut s_ang: Vec<[f64; 3]> = bounds.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
        let s_iters = soft_solver
            .solve(&load, &mut s_bus, &mut s_gen, &mut s_th, Some(&mut s_ang), &OpfOptions::default())
            .unwrap();
        assert!(s_iters >= 0, "elastic TCRP 3-bus failed: {s_iters}");
        let th_slacks = soft_solver.get_thermal_slacks();
        let s_ang_dual: Vec<f64> = s_ang.iter().map(|r| r[2]).collect();
        let s_rep = audit_ac_opf(
            &ends, &buses, &tight_lines, &bounds, &gens_raw, cost_scale, &load,
            &s_bus, &s_gen, &s_th, &s_ang_dual, Some(&th_tcrp), Some(&th_slacks), None, None, 1e-5,
        );
        assert!(s_rep.ok, "elastic TCRP 3-bus audit failed: {s_rep:?}");
        assert!(s_rep.max_thermal_overload_pu > 0.05, "expected active thermal overload");
        assert!(s_rep.thermal_penalty > 0.0);
    }

    #[test]
    fn test_3bus_bus_pq_mismatch_and_audit() {
        let ends = vec![[0, 1], [1, 2], [0, 2]];
        let y = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let lines = vec![
            y.to_line_row(4.0),
            y.to_line_row(4.0),
            y.to_line_row(4.0),
        ];
        let buses = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let cost_scale = 2000.0;
        // Total P capacity = 1.0, total Q capacity = 0.20, but demand at bus 2 is P=1.4, Q=0.55!
        let gens_raw = vec![
            [0.0, 0.0, 0.6, -0.1, 0.1, 100.0, 1000.0, 0.0],
            [1.0, 0.0, 0.4, -0.1, 0.1, 200.0, 2000.0, 0.0],
        ];
        let gens_scaled: Vec<[f64; 7]> = gens_raw
            .iter()
            .map(|r| [r[0], r[1], r[2], r[3], r[4], r[5] / cost_scale, r[6] / cost_scale])
            .collect();
        let load = vec![[0.0, 0.0], [0.0, 0.0], [1.4, 0.55]];
        let bounds = vec![[-1.0, 1.0]; 3];

        // 1. Exact C3 single-tier L1 penalty (w1 = 0.0, c1 = c2 = c_p / cost_scale)
        let cp_s = 100_000.0 / cost_scale;
        let cq_s = 80_000.0 / cost_scale;
        let pq_c3 = vec![[0.0, cp_s, cp_s, 0.0, cq_s, cq_s]; 3];

        let mut solver = OpfSolver::new(&ends, &buses, &lines, &gens_scaled).unwrap();
        solver.set_bus_pq_soft(Some(&pq_c3)).unwrap();
        let mut bus_io = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; 3];
        let mut gen_io = vec![[0.5, 0.05, 0.0, 0.0]; 2];
        let mut th_io = vec![[0.0; 2]; 3];
        let mut ang_io: Vec<[f64; 3]> = bounds.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
        let iters = solver
            .solve(&load, &mut bus_io, &mut gen_io, &mut th_io, Some(&mut ang_io), &OpfOptions::default())
            .unwrap();
        assert!(iters >= 0, "C3 elastic bus P/Q failed: {iters}");
        let pq_slacks = solver.get_bus_pq_slacks();
        let ang_dual: Vec<f64> = ang_io.iter().map(|r| r[2]).collect();
        let rep = audit_ac_opf_ext(
            &ends, &buses, &lines, &bounds, &gens_raw, cost_scale, &load,
            &bus_io, &gen_io, &th_io, &ang_dual,
            None, None, None, None,
            Some(&pq_c3), Some(&pq_slacks),
            None, None, None, None,
            1e-5,
        );
        assert!(rep.ok, "C3 elastic bus P/Q audit failed: {rep:?}");
        assert!(rep.kkt < 1e-6, "kkt={}", rep.kkt);
        assert!(rep.max_bus_p_mismatch_pu > 0.35, "expected active P mismatch");
        assert!(rep.max_bus_q_mismatch_pu > 0.30, "expected active Q mismatch");
        assert!(rep.bus_p_penalty > 0.0 && rep.bus_q_penalty > 0.0);
        // Bus 2 LMP must be capped at exact c_p and c_q (lp = -cp_s, lq = -cq_s)
        assert!((bus_io[2][2] + cp_s).abs() < 1e-5, "lp2={} vs -cp_s={}", bus_io[2][2], -cp_s);
        assert!((bus_io[2][3] + cq_s).abs() < 1e-5, "lq2={} vs -cq_s={}", bus_io[2][3], -cq_s);

        // 2. Two-tier convex penalty (w1 = 0.2, c1 < c2)
        let pq_2t = vec![[0.2, 20_000.0 / cost_scale, cp_s, 0.1, 15_000.0 / cost_scale, cq_s]; 3];
        solver.set_bus_pq_soft(Some(&pq_2t)).unwrap();
        let mut bus_io2 = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; 3];
        let mut gen_io2 = vec![[0.5, 0.05, 0.0, 0.0]; 2];
        let mut th_io2 = vec![[0.0; 2]; 3];
        let mut ang_io2: Vec<[f64; 3]> = bounds.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
        let iters2 = solver
            .solve(&load, &mut bus_io2, &mut gen_io2, &mut th_io2, Some(&mut ang_io2), &OpfOptions::default())
            .unwrap();
        assert!(iters2 >= 0, "2-tier elastic bus P/Q failed: {iters2}");
        let pq_slacks2 = solver.get_bus_pq_slacks();
        let ang_dual2: Vec<f64> = ang_io2.iter().map(|r| r[2]).collect();
        let rep2 = audit_ac_opf_ext(
            &ends, &buses, &lines, &bounds, &gens_raw, cost_scale, &load,
            &bus_io2, &gen_io2, &th_io2, &ang_dual2,
            None, None, None, None,
            Some(&pq_2t), Some(&pq_slacks2),
            None, None, None, None,
            1e-5,
        );
        assert!(rep2.ok, "2-tier elastic bus P/Q audit failed: {rep2:?}");
        assert!(rep2.kkt < 1e-6, "kkt2={}", rep2.kkt);
        assert!(rep2.bus_p_penalty < rep.bus_p_penalty, "2-tier cheaper than flat tier-2");
    }

    #[test]
    fn test_hvdc_3bus_and_two_island_opf_audit() {
        let y = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let cost_scale = 2000.0;

        // (A) 3-bus AC + parallel lossless C3 HVDC link 0->2 (hitting pdc_ub and providing Q support!)
        let ends = vec![[0, 1], [1, 2], [0, 2]];
        let lines = vec![
            y.to_line_row(0.45 * 0.45),
            y.to_line_row(0.45 * 0.45),
            y.to_line_row(0.45 * 0.45),
        ];
        let buses = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let gens_raw = vec![
            [0.0, 0.0, 2.0, -1.0, 1.0, 50.0, 500.0, 0.0],
            [1.0, 0.0, 2.0, -1.0, 1.0, 200.0, 3000.0, 0.0],
        ];
        let gens_scaled: Vec<[f64; 7]> = gens_raw
            .iter()
            .map(|r| [r[0], r[1], r[2], r[3], r[4], r[5] / cost_scale, r[6] / cost_scale])
            .collect();
        let load = vec![[0.0, 0.0], [0.1, 0.05], [1.1, 0.30]];
        let bounds = vec![[-1.0, 1.0]; 3];
        let hvdc = vec![HvdcSpec::c3_lossless(0, 2, 0.50, -0.4, 0.4, -0.4, 0.4)];
        let (dc_e0, dc_p0) = hvdc[0].to_raw();

        let mut solver = OpfSolver::new_with_hvdc(&ends, &buses, &lines, &gens_scaled, &hvdc).unwrap();
        let mut bus_io = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; 3];
        let mut gen_io = vec![[0.6, 0.15, 0.0, 0.0]; 2];
        let mut th_io = vec![[0.0; 2]; 3];
        let mut ang_io: Vec<[f64; 3]> = bounds.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
        let mut hvdc_io = vec![[0.2, 0.0, 0.0, 0.0, 0.0, 0.0]; 1];
        let iters = solver
            .solve_with_hvdc(
                &load, &mut bus_io, &mut gen_io, &mut th_io, Some(&mut ang_io),
                Some(&mut hvdc_io), &OpfOptions::default(),
            )
            .unwrap();
        assert!(iters >= 0, "3-bus + HVDC failed: {iters}");
        let hvdc_aux = solver.get_hvdc_aux();
        let ang_dual: Vec<f64> = ang_io.iter().map(|r| r[2]).collect();
        let rep = audit_ac_opf_ext(
            &ends, &buses, &lines, &bounds, &gens_raw, cost_scale, &load,
            &bus_io, &gen_io, &th_io, &ang_dual,
            None, None, None, None, None, None,
            Some(&[dc_e0]), Some(&[dc_p0]), Some(&hvdc_io), Some(&hvdc_aux),
            1e-5,
        );
        assert!(rep.ok, "3-bus + HVDC audit failed: {rep:?}");
        assert!(rep.kkt < 1e-6 && rep.fb_hvdc < 1e-6);
        assert!((hvdc_io[0][0] - 0.50).abs() < 1e-5, "expected HVDC at upper cap 0.50, got {}", hvdc_io[0][0]);

        // (B) Two disconnected 2-bus AC islands coupled ONLY by an HVDC link (1->2)
        // Island 1: buses 0--1 (bus 0 slack, cheap gen at 0)
        // Island 2: buses 2--3 (bus 2 slack, expensive gen at 2, load at 3)
        let ends_2i = vec![[0, 1], [2, 3]];
        let lines_2i = vec![y.to_line_row(4.0), y.to_line_row(4.0)];
        let buses_2i = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0], // slack island 1
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0], // slack island 2
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let gens_2i_raw = vec![
            [0.0, 0.0, 2.0, -1.0, 1.0, 100.0, 1000.0, 0.0],
            [2.0, 0.0, 2.0, -1.0, 1.0, 100.0, 2500.0, 0.0],
        ];
        let gens_2i_sc: Vec<[f64; 7]> = gens_2i_raw
            .iter()
            .map(|r| [r[0], r[1], r[2], r[3], r[4], r[5] / cost_scale, r[6] / cost_scale])
            .collect();
        let load_2i = vec![[0.0, 0.0], [0.2, 0.05], [0.0, 0.0], [0.9, 0.2]];
        let bounds_2i = vec![[-1.0, 1.0]; 2];

        // B1: Lossless interior HVDC -> exact LMP equalization lp[1] == lp[2]
        let hvdc_2i = vec![HvdcSpec::c3_lossless(1, 2, 2.0, -0.5, 0.5, -0.5, 0.5)];
        let (de_2i, dp_2i) = hvdc_2i[0].to_raw();
        let mut s2i = OpfSolver::new_with_hvdc(&ends_2i, &buses_2i, &lines_2i, &gens_2i_sc, &hvdc_2i).unwrap();
        let mut b2 = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; 4];
        let mut g2 = vec![[0.6, 0.1, 0.0, 0.0]; 2];
        let mut t2 = vec![[0.0; 2]; 2];
        let mut a2: Vec<[f64; 3]> = bounds_2i.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
        let mut h2 = vec![[0.3, 0.0, 0.0, 0.0, 0.0, 0.0]; 1];
        let it2 = s2i
            .solve_with_hvdc(&load_2i, &mut b2, &mut g2, &mut t2, Some(&mut a2), Some(&mut h2), &OpfOptions::default())
            .unwrap();
        assert!(it2 >= 0, "two-island lossless HVDC failed: {it2}");
        let aux2 = s2i.get_hvdc_aux();
        let ad2: Vec<f64> = a2.iter().map(|r| r[2]).collect();
        let rep2 = audit_ac_opf_ext(
            &ends_2i, &buses_2i, &lines_2i, &bounds_2i, &gens_2i_raw, cost_scale, &load_2i,
            &b2, &g2, &t2, &ad2, None, None, None, None, None, None,
            Some(&[de_2i]), Some(&[dp_2i]), Some(&h2), Some(&aux2), 1e-5,
        );
        assert!(rep2.ok, "two-island lossless HVDC audit failed: {rep2:?}");
        assert!(rep2.kkt < 1e-6 && rep2.fb_hvdc < 1e-6);
        assert!((b2[1][2] - b2[2][2]).abs() < 1e-6, "interior lossless HVDC must equalize LMP: lp1={} lp2={}", b2[1][2], b2[2][2]);

        // B2: Bidirectional linear loss + active converter MVA circle
        let hvdc_lossy = vec![HvdcSpec {
            fr_bus: 1, to_bus: 2,
            p_min: -1.5, p_max: 1.5,
            q_fr_min: -0.6, q_fr_max: 0.6, q_to_min: -0.6, q_to_max: 0.6,
            loss0: 0.01, loss1: 0.03,
            s_fr_max: 0.65, s_to_max: 0.65,
            c1: 0.0, c2: 0.0,
        }];
        let (de_l, dp_l) = hvdc_lossy[0].to_raw();
        s2i.set_hvdc(&hvdc_lossy).unwrap();
        let mut b3 = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; 4];
        let mut g3 = vec![[0.6, 0.1, 0.0, 0.0]; 2];
        let mut t3 = vec![[0.0; 2]; 2];
        let mut a3: Vec<[f64; 3]> = bounds_2i.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
        let mut h3 = vec![[0.3, 0.0, 0.0, 0.0, 0.0, 0.0]; 1];
        let it3 = s2i
            .solve_with_hvdc(&load_2i, &mut b3, &mut g3, &mut t3, Some(&mut a3), Some(&mut h3), &OpfOptions::default())
            .unwrap();
        assert!(it3 >= 0, "two-island lossy+MVA HVDC failed: {it3}");
        let aux3 = s2i.get_hvdc_aux();
        let ad3: Vec<f64> = a3.iter().map(|r| r[2]).collect();
        let rep3 = audit_ac_opf_ext(
            &ends_2i, &buses_2i, &lines_2i, &bounds_2i, &gens_2i_raw, cost_scale, &load_2i,
            &b3, &g3, &t3, &ad3, None, None, None, None, None, None,
            Some(&[de_l]), Some(&[dp_l]), Some(&h3), Some(&aux3), 1e-5,
        );
        assert!(rep3.ok, "two-island lossy+MVA HVDC audit failed: {rep3:?}");
        assert!(rep3.kkt < 1e-6 && rep3.fb_hvdc < 1e-6);
        let s_fr = aux3[0][0].hypot(h3[0][1]);
        assert!((s_fr - 0.65).abs() < 1e-4, "expected binding fr converter MVA 0.65, got {s_fr}");
    }
}
