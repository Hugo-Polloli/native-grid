//! Fast, parallel sparse DC-B-matrix + sparse LODF/PTDF N-1 contingency screening engine
//! designed for utility-scale ARPA-E GO Competition Challenge 3 grids (1,576 to 23,643+ buses,
//! 5,000+ contingencies, 18-48 periods).
//!
//! # Key Algorithmic Properties
//! 1. **Exact Grounded Sparse `B` Factorization (Zero Tikhonov Distortion):**
//!    Each connected component gets an exact grounded reference bus (row/column eliminated
//!    from the off-diagonal pattern, diagonal = 1.0), ordered via `fast_min_fill_and_postorder`
//!    and factored ONCE with supernodal scalar `L D L^T` over `native_grid_core::SymbolicPlan`.
//! 2. **Exact Graph-Theoretic + Numerical Islanding Detection:**
//!    Iterative Tarjan bridge finding (`native_grid_core::find_bridges`) plus Sherman-Morrison
//!    denominator guarding (`|1 - b_k * x_kk| <= island_tol`) classify radial/islanding
//!    contingencies cleanly with zero `NaN`/`Inf` propagation.
//! 3. **Sparse-RHS Elimination-Tree Forward Solve + 8-Wide Batched Vectorized Backward Solve:**
//!    Because `e_f - e_t` has at most two nonzeros, forward elimination `L y = e_f - e_t` walks
//!    only the merged ascending elimination-tree ancestors of `f` and `t` (~100-300 nodes even on
//!    20,000-bus grids), followed by a cache-resident 8-wide SIMD-friendly backward sweep
//!    `L^T W = D^{-1} Y` executed in parallel across worker threads.
//! 4. **Zero-Allocation Streaming Multi-Period Screening with Exact Triangle-Inequality Pruning:**
//!    Instead of materializing an `E x K` dense LODF matrix (several GB at 20k buses), each
//!    worker streams over monitored branches per 8-contingency batch, skips provably non-binding
//!    `(e, k)` pairs across all `T` periods with an exact triangle-inequality guard, evaluates
//!    exact `hypot(p_post, q_base)` only on candidates, and returns exact per-`(t, k)` max/sum
//!    overloads, exact ARPA-E C3 penalty costs, and deterministic Top-M UC-MILP N-1 cuts.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use native_grid_core::{fast_min_fill_and_postorder, find_bridges, SymbolicPlan};

mod leverage;
pub use leverage::BranchLeverage;

/// Default threshold on `|1 - b_k * x_kk|` below which a contingency is treated as islanding.
pub const DEFAULT_ISLAND_TOL: f64 = 1e-7;

/// Horizontal batch width for vectorized multi-RHS backward triangular solves.
const BATCH_W: usize = 8;

// Keep roundoff from a single diagonal contribution below 1e-12.
const MAX_AMPLIFICATION: f64 = 4096.;

/// Classification of a single-branch contingency in the DC network model.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ContingencyStatus {
    /// Active non-bridge branch with well-conditioned Sherman-Morrison denominator `1 - b_k * x_kk`.
    Active,
    /// Bridge / radial / near-singular branch whose outage disconnects or destabilizes the grid.
    Islanding,
    /// Branch is already offline (`b_k == 0` or inactive in base case); zero flow redistribution.
    Offline,
}

/// Exact dense LODF column for a single-branch contingency `out_branch`.
#[derive(Clone, Debug)]
pub struct LodfColumn {
    /// Outaged branch index (`0..n_branches`).
    pub out_branch: usize,
    /// Contingency classification (`Active`, `Islanding`, or `Offline`).
    pub status: ContingencyStatus,
    /// Effective Thevenin reactance `x_kk = (e_f - e_t)^T B^{-1} (e_f - e_t)`.
    pub x_kk: f64,
    /// Sherman-Morrison denominator `1 - b_k * x_kk` (`0.0` for `Islanding`, `1.0` for `Offline`).
    pub denom: f64,
    /// Dense LODF vector of length `n_branches`.
    /// For `Active`: `values[out_branch] = -1.0` and `values[e] = b_e * (w_k[f_e] - w_k[t_e]) / denom`.
    /// For `Islanding` / `Offline`: all zeros (guaranteed finite, no `NaN`).
    pub values: Vec<f64>,
}

/// Single violated `(period, contingency, monitored_branch)` tuple for lazy UC-MILP N-1 cuts.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LodfViolation {
    /// Time period index (`0..T`).
    pub period: usize,
    /// Index into the caller's `contingencies` slice (`0..K`).
    pub contingency_idx: usize,
    /// Outaged branch index (`contingencies[contingency_idx]`, in `0..E`).
    pub out_branch: usize,
    /// Monitored branch index (`0..E`, never equal to `out_branch`).
    pub monitored_branch_idx: usize,
    /// Exact line outage distribution factor `LODF[monitored_branch_idx, out_branch]`.
    pub lodf_val: f64,
    /// Thermal overload `s_post - s_max_ctg > 0`.
    pub overload: f64,
    /// Post-contingency DC active flow `f_base[mon, t] + lodf_val * f_base[out, t]`.
    pub p_post: f64,
    /// Post-contingency apparent flow `hypot(p_post, q_base)` (or `|p_post|` if active-only).
    pub s_post: f64,
    /// Effective active-flow limit `sqrt(max(0, s_max_ctg^2 - q_base^2))` for linear N-1 cuts.
    pub s_eff_ctg: f64,
}

/// Configuration for parallel N-1 DC-LODF thermal contingency screening.
#[derive(Copy, Clone, Debug)]
pub struct ScreenConfig {
    /// Maximum number of top violated tuples (`M`) returned in `ScreenReport::top_violations`.
    pub top_m: usize,
    /// Minimum overload strictly above this threshold to be eligible for `top_violations`.
    /// Exact `max_overload`, `sum_overload`, and C3 penalties ALWAYS include every overload `> 0.0`.
    pub cut_tol: f64,
    /// Minimum `|lodf|` threshold for a violation to be eligible for `top_violations`.
    /// Does NOT affect exact overload or penalty totals.
    pub min_cut_lodf: f64,
    /// Number of worker threads (`0` = auto via `std::thread::available_parallelism()`).
    pub num_threads: usize,
}

impl Default for ScreenConfig {
    fn default() -> Self {
        Self {
            top_m: 64,
            cut_tol: 1e-9,
            min_cut_lodf: 0.0,
            num_threads: 0,
        }
    }
}

/// Exact N-1 DC-LODF thermal screening report across `T` periods and `K` contingencies.
#[derive(Clone, Debug)]
pub struct ScreenReport {
    pub n_periods: usize,
    pub n_contingencies: usize,
    /// Classification of each contingency `k in 0..K`.
    pub ctg_status: Vec<ContingencyStatus>,
    /// Number of contingencies classified as `ContingencyStatus::Islanding`.
    pub n_islanding: usize,
    /// Exact per-`(period, contingency)` max thermal overload, indexed `[t * K + k]`.
    pub max_overload: Vec<f64>,
    /// Exact per-`(period, contingency)` sum of thermal overloads across all monitored branches,
    /// indexed `[t * K + k]`.
    pub sum_overload: Vec<f64>,
    /// Exact per-`(period, contingency)` ARPA-E C3 thermal overload penalty cost
    /// `c_s * dt[t] * sum_overload[t, k]` (`>= 0`), indexed `[t * K + k]`.
    pub penalty_cost: Vec<f64>,
    /// Global maximum thermal overload across all `(t, k, e)`.
    pub global_max_overload: f64,
    /// Per-period worst-case C3 contingency penalty `max_k penalty_cost[t, k]` (length `T`).
    pub period_worst_penalty: Vec<f64>,
    /// Per-period average-case C3 contingency penalty `mean_k penalty_cost[t, k]` (length `T`).
    pub period_avg_penalty: Vec<f64>,
    /// Sum over `t` of `period_worst_penalty` (`-z_k_worst_case` in ARPA-E C3).
    pub total_worst_penalty: f64,
    /// Sum over `t` of `period_avg_penalty` (`-z_k_average_case` in ARPA-E C3).
    pub total_avg_penalty: f64,
    /// Combined ARPA-E C3 contingency penalty `total_worst_penalty + total_avg_penalty`.
    pub total_c3_penalty: f64,
    /// Top-M most-violated `(period, contingency_idx, monitored_branch_idx, lodf_val, overload)`
    /// tuples sorted descending by `overload` (deterministic tie-breaking).
    pub top_violations: Vec<LodfViolation>,
}

/// Cached sparse LODF matrix (CSC by contingency) for ultra-fast repeated re-screening across
/// iterative UC-MILP / AC-OPF outer loops when network topology is fixed.
#[derive(Clone, Debug)]
pub struct SparseLodfMatrix {
    n_branches: usize,
    branch_active: Vec<bool>,
    contingencies: Vec<usize>,
    ctg_status: Vec<ContingencyStatus>,
    col_ptr: Vec<usize>,
    mon_branch: Vec<u32>,
    lodf_val: Vec<f64>,
}

/// Wrapper for a bounded min-heap keeping the largest `top_m` violations.
#[derive(Copy, Clone, Debug)]
struct MinHeapViolation(LodfViolation);

impl PartialEq for MinHeapViolation {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for MinHeapViolation {}

/// Order `self` vs `other` so `BinaryHeap` (a max-heap) places the WORST (smallest overload,
/// or largest `(period, contingency_idx, monitored_branch_idx)` on ties) at the root (`peek()`).
impl Ord for MinHeapViolation {
    fn cmp(&self, other: &Self) -> Ordering {
        // Smaller overload should compare GREATER so BinaryHeap pops it first.
        match other.0.overload.total_cmp(&self.0.overload) {
            Ordering::Equal => (
                self.0.period,
                self.0.contingency_idx,
                self.0.monitored_branch_idx,
            )
                .cmp(&(
                    other.0.period,
                    other.0.contingency_idx,
                    other.0.monitored_branch_idx,
                )),
            ord => ord,
        }
    }
}

impl PartialOrd for MinHeapViolation {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn violation_is_better(a: &LodfViolation, b: &LodfViolation) -> bool {
    match a.overload.total_cmp(&b.overload) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => {
            (a.period, a.contingency_idx, a.monitored_branch_idx)
                < (b.period, b.contingency_idx, b.monitored_branch_idx)
        }
    }
}

#[inline]
fn push_top_m(heap: &mut BinaryHeap<MinHeapViolation>, top_m: usize, cand: LodfViolation) {
    if top_m == 0 {
        return;
    }
    if heap.len() < top_m {
        heap.push(MinHeapViolation(cand));
    } else if let Some(worst) = heap.peek() {
        if violation_is_better(&cand, &worst.0) {
            heap.pop();
            heap.push(MinHeapViolation(cand));
        }
    }
}

/// Reusable per-thread workspace for batched sparse triangular solves.
struct SolveWorkspace {
    /// 8-wide ranked bus vector (`[n_buses][8]`).
    x: Vec<[f64; BATCH_W]>,
    /// Scalar forward-solve scratch buffer (`[n_buses]`, always restored to 0.0 on touched nodes).
    y_buf: Vec<f64>,
    /// Allocated only for a transfer that needs residual refinement.
    residual: Vec<f64>,
    /// Merged ascending elimination-tree path for sparse forward solve.
    path: Vec<usize>,
}

impl SolveWorkspace {
    fn new(n_buses: usize) -> Self {
        Self {
            x: vec![[0.0; BATCH_W]; n_buses],
            y_buf: vec![0.0; n_buses],
            residual: Vec::new(),
            path: Vec::with_capacity(256.min(n_buses)),
        }
    }
}

/// Precomputed per-branch / per-period screening metadata for exact triangle-inequality pruning.
struct ScreeningPrecomp {
    n_periods: usize,
    has_q: bool,
    /// `max_t |f_base[e, t]|` for each branch `e`.
    max_f_base_abs: Vec<f64>,
    /// `min_t p_lim_safe[e, t]` for each branch `e` (`INFINITY` if `s_max_ctg[e]` is non-finite).
    min_p_lim_safe: Vec<f64>,
    /// `true` if any period `t` has `|q_base[e, t]| >= s_max_ctg[e]` (or `s_max_ctg[e] <= 0`).
    force_check: Vec<bool>,
    /// Safe active-flow bound `sqrt(max(0, s_max^2 - q^2)) * (1 - 1e-11) - 1e-12`, `[E * T]`.
    p_lim_safe: Vec<f64>,
    /// Exact effective active-flow limit `sqrt(max(0, s_max^2 - q^2))`, `[E * T]`.
    s_eff: Vec<f64>,
    /// Indices of active, monitored (`s_max_ctg[e].is_finite()`) branches.
    monitored_branches: Vec<usize>,
}

/// Parallel sparse DC-B-matrix + sparse LODF/PTDF N-1 contingency screening engine.
///
/// Built once for a fixed network topology (factorizing the grounded sparse DC susceptance
/// matrix `B` via supernodal scalar `L D L^T`), then queried in parallel across arbitrary
/// contingency lists and multi-period operating points with zero matrix re-factorization.
#[derive(Clone, Debug)]
pub struct DcLodfScreener {
    n_buses: usize,
    n_branches: usize,
    n_components: usize,
    island_tol: f64,
    /// `rank[orig_bus] = eliminated_position`.
    rank: Vec<usize>,
    /// `order[eliminated_position] = orig_bus`.
    order: Vec<usize>,
    /// Whether original bus `i` is a grounded component slack bus.
    is_slack: Vec<bool>,
    /// Component id for each original bus.
    comp_id: Vec<usize>,
    /// Original branch endpoints `[from, to]`.
    ends: Vec<[usize; 2]>,
    /// Ranked branch endpoints (`rank[from]`, `rank[to]`).
    branch_rf: Vec<usize>,
    branch_rt: Vec<usize>,
    /// Effective DC susceptance `b_e` (`0.0` for offline or self-loop branches).
    branch_b: Vec<f64>,
    /// Largest incident branch magnitude per ranked bus.
    incident_peak: Vec<f64>,
    /// Whether branch `e` is active in the base-case DC network.
    branch_active: Vec<bool>,
    /// Exact Tarjan bridge status on active edges (`true` => outaging `e` disconnects a component).
    is_bridge: Vec<bool>,
    /// Symbolic factorization plan of reduced grounded `B`.
    plan: SymbolicPlan,
    /// First off-diagonal row index in each column of `L` (`u32::MAX` if leaf/root with deg 0).
    parent_l: Vec<u32>,
    /// Factored lower-triangular `L` values (unit diagonal implied; diagonals hold `D[k]`).
    l_vals: Vec<f64>,
    /// Reciprocal diagonal pivots `1.0 / D[k]` in ranked order.
    d_inv: Vec<f64>,
}

impl DcLodfScreener {
    /// Build and factorize the sparse DC susceptance matrix `B` from positive DC susceptances
    /// `branch_b` (so active DC flow is `f_e = branch_b[e] * (theta_f - theta_t - phi_e)`).
    ///
    /// - `n_buses`: number of buses (`>= 1`).
    /// - `ends`: `[E][2]` branch endpoints `[from_bus, to_bus]` in `0..n_buses`.
    /// - `branch_b`: `[E]` DC susceptance `b_e` (typically `> 0`, e.g. `-b_sr = x / (r^2 + x^2)`
    ///   or `1 / x`; `0.0` marks an offline branch; negative series-compensated branches are
    ///   supported as long as the factored `B` remains nonsingular).
    /// - `branch_active`: optional `[E]` active status mask; if `None`, branches with
    ///   `branch_b[e] != 0.0 && ends[e][0] != ends[e][1]` are active.
    /// - `ref_bus`: optional preferred reference/slack bus for its connected component. Any
    ///   additional connected components automatically ground their highest-degree bus.
    pub fn new(
        n_buses: usize,
        ends: &[[usize; 2]],
        branch_b: &[f64],
        branch_active: Option<&[bool]>,
        ref_bus: Option<usize>,
    ) -> Result<Self, &'static str> {
        if n_buses == 0 {
            return Err("n_buses must be >= 1");
        }
        let n_branches = ends.len();
        if branch_b.len() != n_branches {
            return Err("ends and branch_b length mismatch");
        }
        if let Some(act) = branch_active {
            if act.len() != n_branches {
                return Err("branch_active length mismatch");
            }
        }
        if let Some(rb) = ref_bus {
            if rb >= n_buses {
                return Err("ref_bus out of bounds");
            }
        }

        let mut eff_active = vec![false; n_branches];
        let mut eff_b = vec![0.0f64; n_branches];
        let mut active_mask_u8 = vec![0u8; n_branches];
        let mut bus_deg = vec![0usize; n_buses];

        for e in 0..n_branches {
            let [f, t] = ends[e];
            if f >= n_buses || t >= n_buses {
                return Err("branch endpoint out of bounds");
            }
            let b = branch_b[e];
            if !b.is_finite() {
                return Err("non-finite branch susceptance");
            }
            let is_on = branch_active.map(|m| m[e]).unwrap_or(true);
            if is_on && f != t && b != 0.0 {
                eff_active[e] = true;
                eff_b[e] = b;
                active_mask_u8[e] = 1;
                bus_deg[f] += 1;
                bus_deg[t] += 1;
            }
        }

        // 1. Connected components on active edges + pick 1 slack bus per component.
        let (comp_id, n_components, is_slack) =
            find_components_and_slacks(n_buses, ends, &eff_active, &bus_deg, ref_bus);

        // 2. Exact O(N + E) iterative Tarjan bridge detection (multigraph-safe).
        let is_bridge = find_bridges(n_buses, ends, Some(&active_mask_u8));

        // 3. Build reduced edge list excluding edges incident to slack buses so slack buses
        //    have zero off-diagonal fill-in and zero distortion.
        let mut red_edges: Vec<[usize; 2]> = Vec::with_capacity(n_branches);
        for e in 0..n_branches {
            if eff_active[e] {
                let [f, t] = ends[e];
                if !is_slack[f] && !is_slack[t] {
                    red_edges.push([f, t]);
                }
            }
        }

        // 4. Min-fill + elimination-tree postorder + symbolic factorization plan.
        let mut rank = fast_min_fill_and_postorder(n_buses, &red_edges);
        let mut order = vec![0usize; n_buses];
        for (orig, &rk) in rank.iter().enumerate() {
            order[rk] = orig;
        }
        // A series capacitor can cancel the first diagonal of a
        // nonsingular network. Eliminate its neighbors first.
        if eff_b.iter().any(|&b| b < 0.) {
            let mut diag = vec![0.; n_buses];
            let mut magnitude = vec![0.; n_buses];
            for (end, &b) in ends.iter().zip(&eff_b) {
                for &i in end {
                    diag[i] += b;
                    magnitude[i] += b.abs();
                }
            }
            order.sort_by_key(|&i| !is_slack[i] && diag[i].abs() * MAX_AMPLIFICATION < magnitude[i]);
            for (rk, &bus) in order.iter().enumerate() {
                rank[bus] = rk;
            }
        }
        let red_edges_ranked: Vec<[usize; 2]> = red_edges
            .iter()
            .map(|&[f, t]| [rank[f], rank[t]])
            .collect();
        let plan = SymbolicPlan::new(n_buses, &red_edges_ranked);

        // Precompute parent_l[k] = first off-diagonal row in column k of L.
        let mut parent_l = vec![u32::MAX; n_buses];
        for k in 0..n_buses {
            let rs = plan.col_row_ptr[k] as usize;
            let re = plan.col_row_ptr[k + 1] as usize;
            if rs < re {
                parent_l[k] = plan.row_idx[rs];
            }
        }

        // 5. Assemble lower triangle of exact grounded DC susceptance matrix B.
        let mut l_vals = vec![0.0f64; plan.total_blocks];
        let mut branch_rf = vec![0usize; n_branches];
        let mut branch_rt = vec![0usize; n_branches];
        let mut incident_peak = vec![0.0_f64; n_buses];

        for e in 0..n_branches {
            let [f, t] = ends[e];
            let rf = rank[f];
            let rt = rank[t];
            branch_rf[e] = rf;
            branch_rt[e] = rt;
            if !eff_active[e] {
                continue;
            }
            let b = eff_b[e];
            incident_peak[rf] = incident_peak[rf].max(b.abs());
            incident_peak[rt] = incident_peak[rt].max(b.abs());
            match (is_slack[f], is_slack[t]) {
                (false, false) => {
                    l_vals[plan.col_diag[rf] as usize] += b;
                    l_vals[plan.col_diag[rt] as usize] += b;
                    let (lo, hi) = if rf < rt { (rf, rt) } else { (rt, rf) };
                    let rs = plan.col_row_ptr[lo] as usize;
                    let re = plan.col_row_ptr[lo + 1] as usize;
                    let pos = plan.row_idx[rs..re]
                        .binary_search(&(hi as u32))
                        .map_err(|_| "symbolic pattern missing active edge")?;
                    l_vals[plan.col_diag[lo] as usize + 1 + pos] -= b;
                }
                (true, false) => {
                    l_vals[plan.col_diag[rt] as usize] += b;
                }
                (false, true) => {
                    l_vals[plan.col_diag[rf] as usize] += b;
                }
                (true, true) => {}
            }
        }
        for bus in 0..n_buses {
            if is_slack[bus] {
                l_vals[plan.col_diag[rank[bus]] as usize] = 1.0;
            }
        }

        // 6. Supernodal scalar L D L^T factorization (in-place on l_vals).
        let d_inv = factor_supernodal_ldlt(&plan, &mut l_vals)?;

        Ok(Self {
            n_buses,
            n_branches,
            n_components,
            island_tol: DEFAULT_ISLAND_TOL,
            rank,
            order,
            is_slack,
            comp_id,
            ends: ends.to_vec(),
            branch_rf,
            branch_rt,
            branch_b: eff_b,
            incident_peak,
            branch_active: eff_active,
            is_bridge,
            plan,
            parent_l,
            l_vals,
            d_inv,
        })
    }

    /// Convenience constructor matching ARPA-E C3 series susceptance sign convention
    /// (`branch_b_sr[e] = -x / (r^2 + x^2) < 0` for inductive lines), where positive DC
    /// susceptance is `b_e = -branch_b_sr[e]`.
    pub fn from_series_b_sr(
        n_buses: usize,
        ends: &[[usize; 2]],
        branch_b_sr: &[f64],
        branch_active: Option<&[bool]>,
        ref_bus: Option<usize>,
    ) -> Result<Self, &'static str> {
        let pos_b: Vec<f64> = branch_b_sr.iter().map(|&b| -b).collect();
        Self::new(n_buses, ends, &pos_b, branch_active, ref_bus)
    }

    /// Override the Sherman-Morrison denominator threshold for islanding classification.
    pub fn with_island_tol(mut self, tol: f64) -> Self {
        self.island_tol = tol.max(0.0);
        self
    }

    #[inline]
    pub fn n_buses(&self) -> usize {
        self.n_buses
    }

    #[inline]
    pub fn n_branches(&self) -> usize {
        self.n_branches
    }

    #[inline]
    pub fn n_components(&self) -> usize {
        self.n_components
    }

    /// Number of nonzeros in the factored lower triangle `L` (including diagonals).
    #[inline]
    pub fn factor_nnz(&self) -> usize {
        self.plan.total_blocks
    }

    /// Whether branch `e` is an exact graph bridge among active branches.
    #[inline]
    pub fn is_bridge(&self, branch: usize) -> bool {
        self.is_bridge.get(branch).copied().unwrap_or(false)
    }

    /// Whether original bus `bus` is a grounded slack bus.
    #[inline]
    pub fn is_slack_bus(&self, bus: usize) -> bool {
        self.is_slack.get(bus).copied().unwrap_or(false)
    }

    /// Connected component index of original bus `bus` (`0..n_components`).
    #[inline]
    pub fn bus_component(&self, bus: usize) -> Option<usize> {
        self.comp_id.get(bus).copied()
    }

    /// Solve the base-case DC power flow `B theta = p_inj + M diag(b) phi` using the
    /// pre-factored sparse `B`, returning `(theta_orig, branch_flows)`.
    ///
    /// - `bus_p_inj`: net active power injections at each original bus (`len == n_buses`).
    /// - `branch_phi`: optional phase-shift angles in radians (`len == n_branches`);
    ///   branch flow is `f_e = b_e * (theta[f_e] - theta[t_e] - phi_e)`.
    pub fn solve_dc_flows(
        &self,
        bus_p_inj: &[f64],
        branch_phi: Option<&[f64]>,
    ) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
        if bus_p_inj.len() != self.n_buses {
            return Err("bus_p_inj length mismatch");
        }
        if let Some(phi) = branch_phi {
            if phi.len() != self.n_branches {
                return Err("branch_phi length mismatch");
            }
        }

        let mut rhs_ranked = vec![0.0f64; self.n_buses];
        for orig in 0..self.n_buses {
            if !self.is_slack[orig] {
                rhs_ranked[self.rank[orig]] = bus_p_inj[orig];
            }
        }
        if let Some(phi) = branch_phi {
            for e in 0..self.n_branches {
                if self.branch_active[e] && phi[e] != 0.0 {
                    let b_phi = self.branch_b[e] * phi[e];
                    let [f, t] = self.ends[e];
                    if !self.is_slack[f] {
                        rhs_ranked[self.branch_rf[e]] += b_phi;
                    }
                    if !self.is_slack[t] {
                        rhs_ranked[self.branch_rt[e]] -= b_phi;
                    }
                }
            }
        }

        self.solve_dense_rhs_in_place(&mut rhs_ranked);

        let mut theta = vec![0.0f64; self.n_buses];
        for rk in 0..self.n_buses {
            theta[self.order[rk]] = rhs_ranked[rk];
        }
        let mut flows = vec![0.0f64; self.n_branches];
        for e in 0..self.n_branches {
            if self.branch_active[e] {
                let [f, t] = self.ends[e];
                let phi_e = branch_phi.map(|p| p[e]).unwrap_or(0.0);
                flows[e] = self.branch_b[e] * (theta[f] - theta[t] - phi_e);
            }
        }
        Ok((theta, flows))
    }

    /// Compute exact PTDF column for a unit active-power transfer from `from_bus` to `to_bus`:
    /// `PTDF[e] = b_e * (w[f_e] - w[t_e])`, where `B w = e_{from_bus} - e_{to_bus}`.
    ///
    /// Useful for HVDC line outages and generator-to-slack/bus-to-bus injection sensitivities.
    pub fn compute_ptdf_transfer(
        &self,
        from_bus: usize,
        to_bus: usize,
    ) -> Result<Vec<f64>, &'static str> {
        if from_bus >= self.n_buses || to_bus >= self.n_buses {
            return Err("transfer bus index out of bounds");
        }
        let mut out = vec![0.0f64; self.n_branches];
        if from_bus == to_bus {
            return Ok(out);
        }
        let mut ws = SolveWorkspace::new(self.n_buses);
        let rf = if self.is_slack[from_bus] {
            usize::MAX
        } else {
            self.rank[from_bus]
        };
        let rt = if self.is_slack[to_bus] {
            usize::MAX
        } else {
            self.rank[to_bus]
        };
        let mut pairs = [(usize::MAX, usize::MAX); BATCH_W];
        pairs[0] = (rf, rt);
        self.solve_batch_pairs(&pairs, 1, &mut ws);
        for e in 0..self.n_branches {
            if self.branch_active[e] {
                out[e] = self.branch_b[e] * (ws.x[self.branch_rf[e]][0] - ws.x[self.branch_rt[e]][0]);
            }
        }
        Ok(out)
    }

    /// Compute the exact dense LODF column for a single contingency branch `out_branch`.
    pub fn compute_lodf_column(&self, out_branch: usize) -> Result<LodfColumn, &'static str> {
        let mut cols = self.compute_lodf_columns_parallel(&[out_branch], 1)?;
        Ok(cols.pop().unwrap())
    }

    /// Compute exact dense LODF columns for a list of single-branch contingencies in parallel.
    ///
    /// Warning: for very large `E x K` (e.g. `40,000 x 5,000`), prefer `screen_multi_period`
    /// (zero `E x K` allocation) or `build_sparse_lodf` (dropped tiny entries).
    pub fn compute_lodf_columns_parallel(
        &self,
        contingencies: &[usize],
        num_threads: usize,
    ) -> Result<Vec<LodfColumn>, &'static str> {
        for &eb in contingencies {
            if eb >= self.n_branches {
                return Err("contingency branch index out of bounds");
            }
        }
        let n_ctg = contingencies.len();
        if n_ctg == 0 {
            return Ok(Vec::new());
        }

        let mut results: Vec<Option<LodfColumn>> = vec![None; n_ctg];
        let mut active_indices: Vec<usize> = Vec::with_capacity(n_ctg);
        for (k, &eb) in contingencies.iter().enumerate() {
            if !self.branch_active[eb] {
                results[k] = Some(LodfColumn {
                    out_branch: eb,
                    status: ContingencyStatus::Offline,
                    x_kk: 0.0,
                    denom: 1.0,
                    values: vec![0.0; self.n_branches],
                });
            } else if self.is_bridge[eb] {
                results[k] = Some(LodfColumn {
                    out_branch: eb,
                    status: ContingencyStatus::Islanding,
                    x_kk: 1.0 / self.branch_b[eb],
                    denom: 0.0,
                    values: vec![0.0; self.n_branches],
                });
            } else {
                active_indices.push(k);
            }
        }

        let n_batches = active_indices.len().div_ceil(BATCH_W);
        if n_batches > 0 {
            let workers = resolve_num_threads(num_threads, n_batches);
            let batch_outputs: Vec<Vec<(usize, LodfColumn)>> = run_parallel_batches(
                n_batches,
                workers,
                || SolveWorkspace::new(self.n_buses),
                |batch_idx, ws, out_vec| {
                    let start = batch_idx * BATCH_W;
                    let end = (start + BATCH_W).min(active_indices.len());
                    let count = end - start;
                    let mut pairs = [(usize::MAX, usize::MAX); BATCH_W];
                    let mut ctg_pos = [0usize; BATCH_W];
                    let mut ctg_br = [0usize; BATCH_W];
                    for lane in 0..count {
                        let k = active_indices[start + lane];
                        let eb = contingencies[k];
                        ctg_pos[lane] = k;
                        ctg_br[lane] = eb;
                        pairs[lane] = self.branch_pair_ranked(eb);
                    }
                    let transfers = self.solve_batch_pairs(&pairs, count, ws);

                    for lane in 0..count {
                        let eb = ctg_br[lane];
                        let x_kk = transfers[lane];
                        let denom = 1.0 - self.branch_b[eb] * x_kk;
                        let mut values = vec![0.0f64; self.n_branches];
                        let status = if !denom.is_finite() || denom.abs() <= self.island_tol {
                            ContingencyStatus::Islanding
                        } else {
                            let inv_denom = 1.0 / denom;
                            for e in 0..self.n_branches {
                                if !self.branch_active[e] {
                                    continue;
                                }
                                if e == eb {
                                    values[e] = -1.0;
                                } else {
                                    let dw = ws.x[self.branch_rf[e]][lane]
                                        - ws.x[self.branch_rt[e]][lane];
                                    values[e] = self.branch_b[e] * dw * inv_denom;
                                }
                            }
                            ContingencyStatus::Active
                        };
                        out_vec.push((
                            ctg_pos[lane],
                            LodfColumn {
                                out_branch: eb,
                                status,
                                x_kk,
                                denom: if status == ContingencyStatus::Islanding {
                                    0.0
                                } else {
                                    denom
                                },
                                values,
                            },
                        ));
                    }
                },
            );

            for chunk in batch_outputs {
                for (k, col) in chunk {
                    results[k] = Some(col);
                }
            }
        }

        Ok(results.into_iter().map(|c| c.unwrap()).collect())
    }

    /// Build a compact cached `SparseLodfMatrix` storing only monitored entries with
    /// `|LODF[e, k]| >= lodf_drop_tol` (`e != out_branch`) in parallel.
    pub fn build_sparse_lodf(
        &self,
        contingencies: &[usize],
        lodf_drop_tol: f64,
        num_threads: usize,
    ) -> Result<SparseLodfMatrix, &'static str> {
        for &eb in contingencies {
            if eb >= self.n_branches {
                return Err("contingency branch index out of bounds");
            }
        }
        let n_ctg = contingencies.len();
        let drop_tol = lodf_drop_tol.max(0.0);
        let mut ctg_status = vec![ContingencyStatus::Offline; n_ctg];
        let mut active_indices: Vec<usize> = Vec::with_capacity(n_ctg);
        for (k, &eb) in contingencies.iter().enumerate() {
            if !self.branch_active[eb] {
                ctg_status[k] = ContingencyStatus::Offline;
            } else if self.is_bridge[eb] {
                ctg_status[k] = ContingencyStatus::Islanding;
            } else {
                ctg_status[k] = ContingencyStatus::Active;
                active_indices.push(k);
            }
        }

        let mut per_col: Vec<(ContingencyStatus, Vec<(u32, f64)>)> =
            (0..n_ctg).map(|k| (ctg_status[k], Vec::new())).collect();

        let n_batches = active_indices.len().div_ceil(BATCH_W);
        if n_batches > 0 {
            let workers = resolve_num_threads(num_threads, n_batches);
            let batch_outputs: Vec<Vec<(usize, ContingencyStatus, Vec<(u32, f64)>)>> =
                run_parallel_batches(
                    n_batches,
                    workers,
                    || SolveWorkspace::new(self.n_buses),
                    |batch_idx, ws, out_vec| {
                        let start = batch_idx * BATCH_W;
                        let end = (start + BATCH_W).min(active_indices.len());
                        let count = end - start;
                        let mut pairs = [(usize::MAX, usize::MAX); BATCH_W];
                        let mut ctg_pos = [0usize; BATCH_W];
                        let mut ctg_br = [0usize; BATCH_W];
                        for lane in 0..count {
                            let k = active_indices[start + lane];
                            let eb = contingencies[k];
                            ctg_pos[lane] = k;
                            ctg_br[lane] = eb;
                            pairs[lane] = self.branch_pair_ranked(eb);
                        }
                        let transfers = self.solve_batch_pairs(&pairs, count, ws);

                        let mut lane_status = [ContingencyStatus::Active; BATCH_W];
                        let mut inv_denom = [0.0f64; BATCH_W];
                        let mut lane_entries: [Vec<(u32, f64)>; BATCH_W] =
                            std::array::from_fn(|_| Vec::new());

                        for lane in 0..count {
                            let eb = ctg_br[lane];
                            let x_kk = transfers[lane];
                            let denom = 1.0 - self.branch_b[eb] * x_kk;
                            if !denom.is_finite() || denom.abs() <= self.island_tol {
                                lane_status[lane] = ContingencyStatus::Islanding;
                            } else {
                                inv_denom[lane] = 1.0 / denom;
                            }
                        }

                        for e in 0..self.n_branches {
                            if !self.branch_active[e] {
                                continue;
                            }
                            let be = self.branch_b[e];
                            let xf = ws.x[self.branch_rf[e]];
                            let xt = ws.x[self.branch_rt[e]];
                            for lane in 0..count {
                                if lane_status[lane] != ContingencyStatus::Active
                                    || e == ctg_br[lane]
                                {
                                    continue;
                                }
                                let lodf = be * (xf[lane] - xt[lane]) * inv_denom[lane];
                                if lodf.abs() >= drop_tol && lodf != 0.0 {
                                    lane_entries[lane].push((e as u32, lodf));
                                }
                            }
                        }

                        for lane in 0..count {
                            out_vec.push((
                                ctg_pos[lane],
                                lane_status[lane],
                                std::mem::take(&mut lane_entries[lane]),
                            ));
                        }
                    },
                );

            for chunk in batch_outputs {
                for (k, st, entries) in chunk {
                    per_col[k] = (st, entries);
                }
            }
        }

        let mut col_ptr = Vec::with_capacity(n_ctg + 1);
        let mut total_nnz = 0usize;
        col_ptr.push(0);
        for (k, (st, entries)) in per_col.iter().enumerate() {
            ctg_status[k] = *st;
            total_nnz += entries.len();
            col_ptr.push(total_nnz);
        }
        let mut mon_branch = Vec::with_capacity(total_nnz);
        let mut lodf_val = Vec::with_capacity(total_nnz);
        for (_, entries) in per_col {
            for (e, v) in entries {
                mon_branch.push(e);
                lodf_val.push(v);
            }
        }

        Ok(SparseLodfMatrix {
            n_branches: self.n_branches,
            branch_active: self.branch_active.clone(),
            contingencies: contingencies.to_vec(),
            ctg_status,
            col_ptr,
            mon_branch,
            lodf_val,
        })
    }

    /// Screen all `K x E x T` pairs in parallel using exact streaming LODF solves (zero `E x K`
    /// dense matrix allocation) and exact triangle-inequality pruning.
    ///
    /// - `contingencies`: slice of outaged branch indices (`0..E`), length `K`.
    /// - `n_periods`: number of time periods `T`.
    /// - `f_base`: base-case active flows in branch-major layout `f_base[e * T + t]` (length `E * T`).
    /// - `q_base`: optional base-case reactive flow magnitudes `|q_base[e, t]|` in branch-major
    ///   layout `q_base[e * T + t]` (length `E * T`) for C3 apparent-flow screening
    ///   `sqrt(p_ctg^2 + q_base^2)`. Pass `None` for active-flow-only screening `|p_ctg|`.
    /// - `s_max_ctg`: emergency contingency thermal limits per branch (length `E`; `f64::INFINITY`
    ///   skips monitoring that branch).
    /// - `c_s`: ARPA-E C3 thermal overload penalty rate (`$/(pu*h)` or `$/(MVA*h)`).
    /// - `dt`: period durations in hours (length `T`).
    /// - `config`: Top-M cut count, cut filter tolerances, and thread count.
    #[allow(clippy::too_many_arguments)]
    pub fn screen_multi_period(
        &self,
        contingencies: &[usize],
        n_periods: usize,
        f_base: &[f64],
        q_base: Option<&[f64]>,
        s_max_ctg: &[f64],
        c_s: f64,
        dt: &[f64],
        config: &ScreenConfig,
    ) -> Result<ScreenReport, &'static str> {
        let n_ctg = contingencies.len();
        validate_screen_inputs(
            self.n_branches,
            contingencies,
            n_periods,
            f_base,
            q_base,
            s_max_ctg,
            c_s,
            dt,
        )?;

        if n_ctg == 0 || n_periods == 0 {
            return Ok(empty_screen_report(
                n_periods,
                n_ctg,
                contingencies,
                &self.branch_active,
                &self.is_bridge,
            ));
        }

        let pre = build_screening_precomp(
            self.n_branches,
            &self.branch_active,
            n_periods,
            f_base,
            q_base,
            s_max_ctg,
        );

        // Deduplicate unique outaged branches so repeated contingencies are solved only once.
        let mut branch_to_uid: Vec<u32> = vec![u32::MAX; self.n_branches];
        let mut unique_branches: Vec<usize> = Vec::with_capacity(n_ctg);
        let mut unique_to_ctgs: Vec<Vec<usize>> = Vec::with_capacity(n_ctg);
        let mut ctg_to_uid = vec![0usize; n_ctg];

        for (k, &eb) in contingencies.iter().enumerate() {
            let uid = if branch_to_uid[eb] == u32::MAX {
                let id = unique_branches.len();
                branch_to_uid[eb] = id as u32;
                unique_branches.push(eb);
                unique_to_ctgs.push(vec![k]);
                id
            } else {
                let id = branch_to_uid[eb] as usize;
                unique_to_ctgs[id].push(k);
                id
            };
            ctg_to_uid[k] = uid;
        }

        let n_unique = unique_branches.len();
        let mut unique_status = vec![ContingencyStatus::Offline; n_unique];
        let mut unique_max_ov = vec![0.0f64; n_unique * n_periods];
        let mut unique_sum_ov = vec![0.0f64; n_unique * n_periods];
        let mut active_uids: Vec<usize> = Vec::with_capacity(n_unique);
        let mut offline_uids: Vec<usize> = Vec::new();

        for (uid, &eb) in unique_branches.iter().enumerate() {
            if !self.branch_active[eb] {
                unique_status[uid] = ContingencyStatus::Offline;
                offline_uids.push(uid);
            } else if self.is_bridge[eb] {
                unique_status[uid] = ContingencyStatus::Islanding;
            } else {
                unique_status[uid] = ContingencyStatus::Active;
                active_uids.push(uid);
            }
        }

        let mut global_heap: BinaryHeap<MinHeapViolation> =
            BinaryHeap::with_capacity(config.top_m.saturating_add(1));

        // Base-case screening for offline contingencies (flow is unchanged, LODF = 0, out_branch skipped).
        if !offline_uids.is_empty() {
            let (base_max, base_sum, base_viols) =
                compute_base_overloads_for_offline(&pre, f_base, q_base, s_max_ctg, config);
            for &uid in &offline_uids {
                let eb = unique_branches[uid];
                unique_max_ov[uid * n_periods..(uid + 1) * n_periods].copy_from_slice(&base_max);
                unique_sum_ov[uid * n_periods..(uid + 1) * n_periods].copy_from_slice(&base_sum);
                if config.top_m > 0 && config.min_cut_lodf <= 0.0 {
                    for &k in &unique_to_ctgs[uid] {
                        for &(t, e_mon, over, p_post, s_post, s_eff) in &base_viols {
                            push_top_m(
                                &mut global_heap,
                                config.top_m,
                                LodfViolation {
                                    period: t,
                                    contingency_idx: k,
                                    out_branch: eb,
                                    monitored_branch_idx: e_mon,
                                    lodf_val: 0.0,
                                    overload: over,
                                    p_post,
                                    s_post,
                                    s_eff_ctg: s_eff,
                                },
                            );
                        }
                    }
                }
            }
        }

        // Parallel 8-wide batched sparse triangular solve + streaming screening over active unique contingencies.
        let n_batches = active_uids.len().div_ceil(BATCH_W);
        if n_batches > 0 {
            let workers = resolve_num_threads(num_threads_from(config), n_batches);

            struct ThreadScreenAcc {
                ws: SolveWorkspace,
                // (uid, status, max_ov[T], sum_ov[T])
                results: Vec<(usize, ContingencyStatus, Vec<f64>, Vec<f64>)>,
                heap: BinaryHeap<MinHeapViolation>,
            }

            let next_batch = AtomicUsize::new(0);
            let thread_accs: Vec<ThreadScreenAcc> = if workers <= 1 {
                let mut acc = ThreadScreenAcc {
                    ws: SolveWorkspace::new(self.n_buses),
                    results: Vec::with_capacity(active_uids.len()),
                    heap: BinaryHeap::with_capacity(config.top_m.saturating_add(1)),
                };
                for b in 0..n_batches {
                    self.process_screen_batch(
                        b,
                        &active_uids,
                        &unique_branches,
                        &unique_to_ctgs,
                        &pre,
                        f_base,
                        q_base,
                        s_max_ctg,
                        config,
                        &mut acc.ws,
                        &mut acc.results,
                        &mut acc.heap,
                    );
                }
                vec![acc]
            } else {
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers);
                    for _ in 0..workers {
                        handles.push(scope.spawn(|| {
                            let mut acc = ThreadScreenAcc {
                                ws: SolveWorkspace::new(self.n_buses),
                                results: Vec::with_capacity(
                                    (active_uids.len() / workers).saturating_add(BATCH_W),
                                ),
                                heap: BinaryHeap::with_capacity(config.top_m.saturating_add(1)),
                            };
                            loop {
                                let b = next_batch.fetch_add(1, AtomicOrdering::Relaxed);
                                if b >= n_batches {
                                    break;
                                }
                                self.process_screen_batch(
                                    b,
                                    &active_uids,
                                    &unique_branches,
                                    &unique_to_ctgs,
                                    &pre,
                                    f_base,
                                    q_base,
                                    s_max_ctg,
                                    config,
                                    &mut acc.ws,
                                    &mut acc.results,
                                    &mut acc.heap,
                                );
                            }
                            acc
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("LODF worker thread panicked"))
                        .collect()
                })
            };

            for acc in thread_accs {
                for (uid, status, max_ov, sum_ov) in acc.results {
                    unique_status[uid] = status;
                    unique_max_ov[uid * n_periods..(uid + 1) * n_periods].copy_from_slice(&max_ov);
                    unique_sum_ov[uid * n_periods..(uid + 1) * n_periods].copy_from_slice(&sum_ov);
                }
                for item in acc.heap {
                    push_top_m(&mut global_heap, config.top_m, item.0);
                }
            }
        }

        Ok(assemble_screen_report(
            n_periods,
            n_ctg,
            &ctg_to_uid,
            &unique_status,
            &unique_max_ov,
            &unique_sum_ov,
            c_s,
            dt,
            global_heap,
        ))
    }

    /// Convenience single-period wrapper around `screen_multi_period` (`T = 1`, `dt = [1.0]`).
    #[allow(clippy::too_many_arguments)]
    pub fn screen_single_period(
        &self,
        contingencies: &[usize],
        f_base: &[f64],
        q_base: Option<&[f64]>,
        s_max_ctg: &[f64],
        c_s: f64,
        dt_hours: f64,
        config: &ScreenConfig,
    ) -> Result<ScreenReport, &'static str> {
        self.screen_multi_period(
            contingencies,
            1,
            f_base,
            q_base,
            s_max_ctg,
            c_s,
            &[dt_hours],
            config,
        )
    }

    #[inline]
    fn branch_pair_ranked(&self, branch: usize) -> (usize, usize) {
        let [f, t] = self.ends[branch];
        let rf = if self.is_slack[f] {
            usize::MAX
        } else {
            self.branch_rf[branch]
        };
        let rt = if self.is_slack[t] {
            usize::MAX
        } else {
            self.branch_rt[branch]
        };
        (rf, rt)
    }

    /// Solve `B x = rhs` in-place for a general dense RHS in ranked bus order.
    fn solve_dense_rhs_in_place(&self, rhs: &mut [f64]) {
        let n = self.n_buses;
        for k in 0..n {
            let yk = rhs[k];
            if yk != 0.0 {
                let rs = self.plan.col_row_ptr[k] as usize;
                let re = self.plan.col_row_ptr[k + 1] as usize;
                let base = self.plan.col_diag[k] as usize + 1;
                let rows = &self.plan.row_idx[rs..re];
                let lvals = &self.l_vals[base..base + (re - rs)];
                for p in 0..rows.len() {
                    rhs[rows[p] as usize] -= lvals[p] * yk;
                }
            }
        }
        for k in (0..n).rev() {
            let mut xk = rhs[k] * self.d_inv[k];
            let rs = self.plan.col_row_ptr[k] as usize;
            let re = self.plan.col_row_ptr[k + 1] as usize;
            let base = self.plan.col_diag[k] as usize + 1;
            let rows = &self.plan.row_idx[rs..re];
            let lvals = &self.l_vals[base..base + (re - rs)];
            for p in 0..rows.len() {
                xk -= lvals[p] * rhs[rows[p] as usize];
            }
            rhs[k] = xk;
        }
    }

    // Merge both elimination-tree paths and apply L^{-1} to e_f - e_t.
    // The caller clears the visited entries after using them.
    fn forward_pair(&self, mut u: usize, mut v: usize, path: &mut Vec<usize>, y: &mut [f64]) {
        path.clear();
        if u == v { return; }
        if u != usize::MAX { y[u] = 1.; }
        if v != usize::MAX { y[v] = -1.; }
        while u != usize::MAX || v != usize::MAX {
            let k = u.min(v);
            path.push(k);
            let parent = self.parent_l[k];
            let next = if parent == u32::MAX { usize::MAX } else { parent as usize };
            if u == k { u = next; }
            if v == k { v = next; }
            let yk = y[k];
            if yk != 0. {
                let begin = self.plan.col_row_ptr[k] as usize;
                let end = self.plan.col_row_ptr[k + 1] as usize;
                let offset = self.plan.col_diag[k] as usize + 1;
                for (j, &r) in self.plan.row_idx[begin..end].iter().enumerate() {
                    y[r as usize] -= self.l_vals[offset + j] * yk;
                }
            }
        }
    }

    /// Solve up to `BATCH_W` two-nonzero RHS systems `B W[:, lane] = e_{rf} - e_{rt}`
    /// using sparse elimination-tree forward solves + 8-wide vectorized backward sweep.
    fn solve_batch_pairs(
        &self,
        pairs: &[(usize, usize); BATCH_W],
        active_lanes: usize,
        ws: &mut SolveWorkspace,
    ) -> [f64; BATCH_W] {
        let n = self.n_buses;
        ws.x.fill([0.0; BATCH_W]);

        let col_diag = &self.plan.col_diag;
        let col_row_ptr = &self.plan.col_row_ptr;
        let row_idx = &self.plan.row_idx;
        let l_vals = &self.l_vals;
        let d_inv = &self.d_inv;
        for lane in 0..active_lanes {
            let (rf, rt) = pairs[lane];
            self.forward_pair(rf, rt, &mut ws.path, &mut ws.y_buf);
            for &k in &ws.path {
                ws.x[k][lane] = ws.y_buf[k] * d_inv[k];
                ws.y_buf[k] = 0.0;
            }
        }

        // 2. Vectorized 8-wide backward sweep L^T W = D^{-1} Y.
        for k in (0..n).rev() {
            let rs = col_row_ptr[k] as usize;
            let re = col_row_ptr[k + 1] as usize;
            let deg = re - rs;
            if deg == 0 {
                continue;
            }
            let mut acc = ws.x[k];
            let base = col_diag[k] as usize + 1;
            let rows = &row_idx[rs..re];
            let lv = &l_vals[base..base + deg];
            for p in 0..deg {
                let l = lv[p];
                let xr = ws.x[rows[p] as usize];
                for lane in 0..BATCH_W {
                    acc[lane] -= l * xr[lane];
                }
            }
            ws.x[k] = acc;
        }
        let mut transfers = [0.; BATCH_W];
        for (lane, &(p, q)) in pairs[..active_lanes].iter().enumerate() {
            let at = |i| ws.x.get(i).map_or(0., |row: &[f64; BATCH_W]| row[lane]);
            let x = at(p) - at(q);
            transfers[lane] = if self.needs_refinement(p, q, x) {
                for (v, row) in ws.y_buf.iter_mut().zip(&ws.x) {
                    *v = row[lane];
                }
                let corrected = self.refine_transfer(p, q, &mut ws.y_buf, &mut ws.residual);
                for (v, row) in ws.y_buf.iter_mut().zip(&mut ws.x) {
                    row[lane] = std::mem::take(v);
                }
                corrected
            } else {
                x
            };
        }
        transfers
    }

    #[allow(clippy::too_many_arguments)]
    fn process_screen_batch(
        &self,
        batch_idx: usize,
        active_uids: &[usize],
        unique_branches: &[usize],
        unique_to_ctgs: &[Vec<usize>],
        pre: &ScreeningPrecomp,
        f_base: &[f64],
        q_base: Option<&[f64]>,
        s_max_ctg: &[f64],
        config: &ScreenConfig,
        ws: &mut SolveWorkspace,
        out_results: &mut Vec<(usize, ContingencyStatus, Vec<f64>, Vec<f64>)>,
        heap: &mut BinaryHeap<MinHeapViolation>,
    ) {
        let start = batch_idx * BATCH_W;
        let end = (start + BATCH_W).min(active_uids.len());
        let count = end - start;
        let t_len = pre.n_periods;

        let mut pairs = [(usize::MAX, usize::MAX); BATCH_W];
        let mut uids = [0usize; BATCH_W];
        let mut ctg_br = [0usize; BATCH_W];
        let mut max_fk_abs = [0.0f64; BATCH_W];

        for lane in 0..count {
            let uid = active_uids[start + lane];
            let eb = unique_branches[uid];
            uids[lane] = uid;
            ctg_br[lane] = eb;
            pairs[lane] = self.branch_pair_ranked(eb);
            max_fk_abs[lane] = pre.max_f_base_abs[eb];
        }

        let transfers = self.solve_batch_pairs(&pairs, count, ws);

        let mut lane_status = [ContingencyStatus::Active; BATCH_W];
        let mut inv_denom = [0.0f64; BATCH_W];
        let mut any_valid = false;
        for lane in 0..count {
            let eb = ctg_br[lane];
            let x_kk = transfers[lane];
            let denom = 1.0 - self.branch_b[eb] * x_kk;
            if !denom.is_finite() || denom.abs() <= self.island_tol {
                lane_status[lane] = ContingencyStatus::Islanding;
            } else {
                inv_denom[lane] = 1.0 / denom;
                any_valid = true;
            }
        }

        let mut lane_max_ov: [Vec<f64>; BATCH_W] =
            std::array::from_fn(|l| if l < count { vec![0.0; t_len] } else { Vec::new() });
        let mut lane_sum_ov: [Vec<f64>; BATCH_W] =
            std::array::from_fn(|l| if l < count { vec![0.0; t_len] } else { Vec::new() });

        if any_valid {
            let has_q = pre.has_q;
            let q_slice_all = q_base.unwrap_or(&[]);
            let top_m = config.top_m;
            let cut_tol = config.cut_tol;
            let min_cut_lodf = config.min_cut_lodf;

            for &e in &pre.monitored_branches {
                let be = self.branch_b[e];
                let xf = ws.x[self.branch_rf[e]];
                let xt = ws.x[self.branch_rt[e]];
                let max_fe = pre.max_f_base_abs[e];
                let min_plim = pre.min_p_lim_safe[e];
                let force_e = pre.force_check[e];
                let s_max = s_max_ctg[e];
                let row_off = e * t_len;
                let fe_row = &f_base[row_off..row_off + t_len];
                let plim_row = &pre.p_lim_safe[row_off..row_off + t_len];

                for lane in 0..count {
                    if lane_status[lane] != ContingencyStatus::Active || e == ctg_br[lane] {
                        continue;
                    }
                    let lodf = be * (xf[lane] - xt[lane]) * inv_denom[lane];
                    // Exact triangle-inequality pruning across ALL T periods simultaneously.
                    if !force_e && max_fe + lodf.abs() * max_fk_abs[lane] <= min_plim {
                        continue;
                    }

                    let fk_row = &f_base[ctg_br[lane] * t_len..(ctg_br[lane] + 1) * t_len];
                    let qe_row = if has_q {
                        &q_slice_all[row_off..row_off + t_len]
                    } else {
                        &[]
                    };
                    let seff_row = &pre.s_eff[row_off..row_off + t_len];
                    let max_ov = &mut lane_max_ov[lane];
                    let sum_ov = &mut lane_sum_ov[lane];
                    let emit_cuts = top_m > 0 && lodf.abs() >= min_cut_lodf;

                    for t in 0..t_len {
                        let p_post = fe_row[t] + lodf * fk_row[t];
                        if !force_e && p_post.abs() <= plim_row[t] {
                            continue;
                        }
                        let s_post = if has_q {
                            p_post.hypot(qe_row[t])
                        } else {
                            p_post.abs()
                        };
                        let over = s_post - s_max;
                        if over > 0.0 {
                            if over > max_ov[t] {
                                max_ov[t] = over;
                            }
                            sum_ov[t] += over;
                            if emit_cuts && over > cut_tol {
                                let seff = seff_row[t];
                                for &k in &unique_to_ctgs[uids[lane]] {
                                    push_top_m(
                                        heap,
                                        top_m,
                                        LodfViolation {
                                            period: t,
                                            contingency_idx: k,
                                            out_branch: ctg_br[lane],
                                            monitored_branch_idx: e,
                                            lodf_val: lodf,
                                            overload: over,
                                            p_post,
                                            s_post,
                                            s_eff_ctg: seff,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        for lane in 0..count {
            out_results.push((
                uids[lane],
                lane_status[lane],
                std::mem::take(&mut lane_max_ov[lane]),
                std::mem::take(&mut lane_sum_ov[lane]),
            ));
        }
    }
}

impl SparseLodfMatrix {
    #[inline]
    pub fn n_branches(&self) -> usize {
        self.n_branches
    }

    #[inline]
    pub fn n_contingencies(&self) -> usize {
        self.contingencies.len()
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.lodf_val.len()
    }

    #[inline]
    pub fn ctg_status(&self) -> &[ContingencyStatus] {
        &self.ctg_status
    }

    /// Monitored branch indices and LODF values stored for contingency `k`.
    #[inline]
    pub fn column(&self, k: usize) -> (&[u32], &[f64]) {
        let s = self.col_ptr[k];
        let e = self.col_ptr[k + 1];
        (&self.mon_branch[s..e], &self.lodf_val[s..e])
    }

    /// Screen multi-period base flows using the precomputed sparse LODF entries in parallel.
    ///
    /// Note: any monitored branch whose base-case flow already violates `s_max_ctg` (even if its
    /// `|lodf|` was dropped below `lodf_drop_tol`) is still checked if its entry is present; for
    /// 100% exact screening with zero truncation, build with `lodf_drop_tol = 0.0` or call
    /// `DcLodfScreener::screen_multi_period`.
    #[allow(clippy::too_many_arguments)]
    pub fn screen_multi_period(
        &self,
        n_periods: usize,
        f_base: &[f64],
        q_base: Option<&[f64]>,
        s_max_ctg: &[f64],
        c_s: f64,
        dt: &[f64],
        config: &ScreenConfig,
    ) -> Result<ScreenReport, &'static str> {
        let n_ctg = self.contingencies.len();
        validate_screen_inputs(
            self.n_branches,
            &self.contingencies,
            n_periods,
            f_base,
            q_base,
            s_max_ctg,
            c_s,
            dt,
        )?;
        if n_ctg == 0 || n_periods == 0 {
            let n_islanding = self
                .ctg_status
                .iter()
                .filter(|&&s| s == ContingencyStatus::Islanding)
                .count();
            return Ok(ScreenReport {
                n_periods,
                n_contingencies: n_ctg,
                ctg_status: self.ctg_status.clone(),
                n_islanding,
                max_overload: vec![0.0; n_periods * n_ctg],
                sum_overload: vec![0.0; n_periods * n_ctg],
                penalty_cost: vec![0.0; n_periods * n_ctg],
                global_max_overload: 0.0,
                period_worst_penalty: vec![0.0; n_periods],
                period_avg_penalty: vec![0.0; n_periods],
                total_worst_penalty: 0.0,
                total_avg_penalty: 0.0,
                total_c3_penalty: 0.0,
                top_violations: Vec::new(),
            });
        }

        let pre = build_screening_precomp(
            self.n_branches,
            &self.branch_active,
            n_periods,
            f_base,
            q_base,
            s_max_ctg,
        );

        // Precompute exact base-case overloads across ALL active monitored branches so that
        // branches omitted from sparse column `k` (e.g. zero LODF across islands or dropped
        // below `lodf_drop_tol`) still contribute their exact base-case overload.
        let q_slice_all = q_base.unwrap_or(&[]);
        let has_q = pre.has_q;
        let mut base_sum_ov = vec![0.0f64; n_periods];
        let mut base_max_ov = vec![0.0f64; n_periods];
        let mut base_over_by_branch: Vec<Option<Vec<f64>>> = vec![None; self.n_branches];
        let mut base_viol_branches: Vec<usize> = Vec::new();
        for &e in &pre.monitored_branches {
            let smax = s_max_ctg[e];
            let row_off = e * n_periods;
            let mut row_ov: Option<Vec<f64>> = None;
            for t in 0..n_periods {
                let p = f_base[row_off + t];
                let s = if has_q {
                    p.hypot(q_slice_all[row_off + t])
                } else {
                    p.abs()
                };
                let over = s - smax;
                if over > 0.0 {
                    if over > base_max_ov[t] {
                        base_max_ov[t] = over;
                    }
                    base_sum_ov[t] += over;
                    row_ov.get_or_insert_with(|| vec![0.0; n_periods])[t] = over;
                }
            }
            if let Some(ov_vec) = row_ov {
                base_over_by_branch[e] = Some(ov_vec);
                base_viol_branches.push(e);
            }
        }

        let workers = resolve_num_threads(num_threads_from(config), n_ctg);
        let next_k = AtomicUsize::new(0);

        let screen_one = |k: usize, heap: &mut BinaryHeap<MinHeapViolation>| -> (Vec<f64>, Vec<f64>) {
            match self.ctg_status[k] {
                ContingencyStatus::Islanding => return (vec![0.0; n_periods], vec![0.0; n_periods]),
                ContingencyStatus::Offline => {
                    if config.top_m > 0 && config.min_cut_lodf <= 0.0 {
                        let eb = self.contingencies[k];
                        for &e in &base_viol_branches {
                            let ov_vec = base_over_by_branch[e].as_ref().unwrap();
                            let row_off = e * n_periods;
                            let smax = s_max_ctg[e];
                            for t in 0..n_periods {
                                let over = ov_vec[t];
                                if over > config.cut_tol {
                                    let p = f_base[row_off + t];
                                    push_top_m(
                                        heap,
                                        config.top_m,
                                        LodfViolation {
                                            period: t,
                                            contingency_idx: k,
                                            out_branch: eb,
                                            monitored_branch_idx: e,
                                            lodf_val: 0.0,
                                            overload: over,
                                            p_post: p,
                                            s_post: smax + over,
                                            s_eff_ctg: pre.s_eff[row_off + t],
                                        },
                                    );
                                }
                            }
                        }
                    }
                    return (base_max_ov.clone(), base_sum_ov.clone());
                }
                ContingencyStatus::Active => {}
            }

            let eb = self.contingencies[k];
            let fk_row = &f_base[eb * n_periods..(eb + 1) * n_periods];
            let max_fk = pre.max_f_base_abs[eb];
            let (mons, lodfs) = self.column(k);

            let mut max_ov = vec![0.0f64; n_periods];
            let mut sum_ov = base_sum_ov.clone();
            if let Some(eb_ov) = &base_over_by_branch[eb] {
                for t in 0..n_periods {
                    sum_ov[t] = (sum_ov[t] - eb_ov[t]).max(0.0);
                }
            }

            // First incorporate base-case violations on branches NOT in `mons` (sorted ascending).
            for &e in &base_viol_branches {
                if e == eb || mons.binary_search(&(e as u32)).is_ok() {
                    continue;
                }
                let ov_vec = base_over_by_branch[e].as_ref().unwrap();
                let row_off = e * n_periods;
                let smax = s_max_ctg[e];
                for t in 0..n_periods {
                    let over = ov_vec[t];
                    if over > 0.0 {
                        if over > max_ov[t] {
                            max_ov[t] = over;
                        }
                        if config.top_m > 0 && config.min_cut_lodf <= 0.0 && over > config.cut_tol {
                            let p = f_base[row_off + t];
                            push_top_m(
                                heap,
                                config.top_m,
                                LodfViolation {
                                    period: t,
                                    contingency_idx: k,
                                    out_branch: eb,
                                    monitored_branch_idx: e,
                                    lodf_val: 0.0,
                                    overload: over,
                                    p_post: p,
                                    s_post: smax + over,
                                    s_eff_ctg: pre.s_eff[row_off + t],
                                },
                            );
                        }
                    }
                }
            }

            for idx in 0..mons.len() {
                let e = mons[idx] as usize;
                let s_max = s_max_ctg[e];
                if !s_max.is_finite() {
                    continue;
                }
                let lodf = lodfs[idx];
                let base_ov_opt = base_over_by_branch[e].as_deref();
                let force_e = pre.force_check[e];
                if base_ov_opt.is_none()
                    && !force_e
                    && pre.max_f_base_abs[e] + lodf.abs() * max_fk <= pre.min_p_lim_safe[e]
                {
                    continue;
                }
                let row_off = e * n_periods;
                let fe_row = &f_base[row_off..row_off + n_periods];
                let plim_row = &pre.p_lim_safe[row_off..row_off + n_periods];
                let seff_row = &pre.s_eff[row_off..row_off + n_periods];
                let qe_row = if has_q {
                    &q_slice_all[row_off..row_off + n_periods]
                } else {
                    &[]
                };
                let emit_cuts = config.top_m > 0 && lodf.abs() >= config.min_cut_lodf;

                for t in 0..n_periods {
                    let b_ov = base_ov_opt.map(|v| v[t]).unwrap_or(0.0);
                    let p_post = fe_row[t] + lodf * fk_row[t];
                    let over = if !force_e && p_post.abs() <= plim_row[t] {
                        0.0
                    } else {
                        let s_post = if has_q {
                            p_post.hypot(qe_row[t])
                        } else {
                            p_post.abs()
                        };
                        (s_post - s_max).max(0.0)
                    };
                    if over != b_ov {
                        sum_ov[t] = (sum_ov[t] - b_ov + over).max(0.0);
                    }
                    if over > 0.0 {
                        if over > max_ov[t] {
                            max_ov[t] = over;
                        }
                        if emit_cuts && over > config.cut_tol {
                            push_top_m(
                                heap,
                                config.top_m,
                                LodfViolation {
                                    period: t,
                                    contingency_idx: k,
                                    out_branch: eb,
                                    monitored_branch_idx: e,
                                    lodf_val: lodf,
                                    overload: over,
                                    p_post,
                                    s_post: s_max + over,
                                    s_eff_ctg: seff_row[t],
                                },
                            );
                        }
                    }
                }
            }
            (max_ov, sum_ov)
        };

        let mut per_ctg_max = vec![0.0f64; n_ctg * n_periods];
        let mut per_ctg_sum = vec![0.0f64; n_ctg * n_periods];
        let mut global_heap = BinaryHeap::with_capacity(config.top_m.saturating_add(1));

        if workers <= 1 {
            for k in 0..n_ctg {
                let (m, s) = screen_one(k, &mut global_heap);
                per_ctg_max[k * n_periods..(k + 1) * n_periods].copy_from_slice(&m);
                per_ctg_sum[k * n_periods..(k + 1) * n_periods].copy_from_slice(&s);
            }
        } else {
            let chunks: Vec<(Vec<(usize, Vec<f64>, Vec<f64>)>, BinaryHeap<MinHeapViolation>)> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers);
                    for _ in 0..workers {
                        handles.push(scope.spawn(|| {
                            let mut local = Vec::new();
                            let mut heap = BinaryHeap::with_capacity(config.top_m.saturating_add(1));
                            loop {
                                let k = next_k.fetch_add(1, AtomicOrdering::Relaxed);
                                if k >= n_ctg {
                                    break;
                                }
                                let (m, s) = screen_one(k, &mut heap);
                                local.push((k, m, s));
                            }
                            (local, heap)
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("SparseLODF worker panicked"))
                        .collect()
                });
            for (local, heap) in chunks {
                for (k, m, s) in local {
                    per_ctg_max[k * n_periods..(k + 1) * n_periods].copy_from_slice(&m);
                    per_ctg_sum[k * n_periods..(k + 1) * n_periods].copy_from_slice(&s);
                }
                for item in heap {
                    push_top_m(&mut global_heap, config.top_m, item.0);
                }
            }
        }

        let ctg_to_uid: Vec<usize> = (0..n_ctg).collect();
        Ok(assemble_screen_report(
            n_periods,
            n_ctg,
            &ctg_to_uid,
            &self.ctg_status,
            &per_ctg_max,
            &per_ctg_sum,
            c_s,
            dt,
            global_heap,
        ))
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn find_components_and_slacks(
    n_buses: usize,
    ends: &[[usize; 2]],
    active: &[bool],
    bus_deg: &[usize],
    ref_bus: Option<usize>,
) -> (Vec<usize>, usize, Vec<bool>) {
    let mut ptr = vec![0usize; n_buses + 1];
    for i in 0..n_buses {
        ptr[i + 1] = ptr[i] + bus_deg[i];
    }
    let mut adj = vec![0usize; ptr[n_buses]];
    let mut pos = ptr[..n_buses].to_vec();
    for (e, &[f, t]) in ends.iter().enumerate() {
        if active[e] {
            adj[pos[f]] = t;
            pos[f] += 1;
            adj[pos[t]] = f;
            pos[t] += 1;
        }
    }

    let mut comp_id = vec![usize::MAX; n_buses];
    let mut is_slack = vec![false; n_buses];
    let mut stack = Vec::with_capacity(n_buses);
    let mut n_comps = 0usize;

    for s in 0..n_buses {
        if comp_id[s] != usize::MAX {
            continue;
        }
        let cid = n_comps;
        n_comps += 1;
        comp_id[s] = cid;
        stack.push(s);
        let mut best_bus = s;
        let mut best_deg = bus_deg[s];
        let mut has_pref = ref_bus == Some(s);

        while let Some(u) = stack.pop() {
            for &v in &adj[ptr[u]..ptr[u + 1]] {
                if comp_id[v] == usize::MAX {
                    comp_id[v] = cid;
                    stack.push(v);
                    if ref_bus == Some(v) {
                        has_pref = true;
                        best_bus = v;
                    } else if !has_pref && bus_deg[v] > best_deg {
                        best_deg = bus_deg[v];
                        best_bus = v;
                    }
                }
            }
        }
        is_slack[best_bus] = true;
    }

    (comp_id, n_comps, is_slack)
}

/// Supernodal scalar `L D L^T` factorization on `SymbolicPlan`.
/// Stores `L` below diagonal (unit diagonal implied) and leaves `D[k]` on the diagonal;
/// returns `d_inv[k] = 1.0 / D[k]`.
fn factor_supernodal_ldlt(plan: &SymbolicPlan, vals: &mut [f64]) -> Result<Vec<f64>, &'static str> {
    let n = plan.n;
    let mut d_inv = vec![0.0f64; n];
    let max_w = plan.max_sn_w.max(1);
    let max_r = plan.max_deg.max(1);

    let mut col_l_intra = vec![0.0f64; max_w];
    let mut col_dl_intra = vec![0.0f64; max_w];
    let mut col_l_off = vec![0.0f64; max_r];
    // Row-major `[r][w]` panels for contiguous inner dot products in the trailing update.
    let mut l_row = vec![0.0f64; max_r * max_w];
    let mut dl_row = vec![0.0f64; max_r * max_w];

    let col_diag = &plan.col_diag;
    let sn_upd = &plan.sn_upd;

    for sn in &plan.supernodes {
        let k0 = sn.k0 as usize;
        let w = sn.width as usize;
        let r = sn.row_len as usize;
        let upd_start = sn.upd_start as usize;

        for j in 0..w {
            let col = k0 + j;
            let base = col_diag[col] as usize;
            let dj = vals[base];
            if !dj.is_finite() || dj.abs() <= 1e-13 {
                return Err("singular or ill-conditioned DC susceptance matrix");
            }
            let inv_dj = 1.0 / dj;
            d_inv[col] = inv_dj;

            for i in (j + 1)..w {
                let a_ij = vals[base + (i - j)];
                let l_ij = a_ij * inv_dj;
                vals[base + (i - j)] = l_ij;
                col_l_intra[i] = l_ij;
                col_dl_intra[i] = a_ij;
            }

            let off_base = base + (w - j);
            for p in 0..r {
                let a_pj = vals[off_base + p];
                let l_pj = a_pj * inv_dj;
                vals[off_base + p] = l_pj;
                col_l_off[p] = l_pj;
                l_row[p * w + j] = l_pj;
                dl_row[p * w + j] = a_pj;
            }

            // Rank-1 update on remaining columns inside the same supernode.
            for jj in (j + 1)..w {
                let col_jj = k0 + jj;
                let base_jj = col_diag[col_jj] as usize;
                let dl_jj = col_dl_intra[jj];
                vals[base_jj] -= col_l_intra[jj] * dl_jj;
                for i in (jj + 1)..w {
                    vals[base_jj + (i - jj)] -= col_l_intra[i] * dl_jj;
                }
                let off_jj = base_jj + (w - jj);
                for p in 0..r {
                    vals[off_jj + p] -= col_l_off[p] * dl_jj;
                }
            }
        }

        // Dense rank-w symmetric trailing update into ancestor columns via precomputed sn_upd.
        if r > 0 {
            let mut u_idx = upd_start;
            if w == 1 {
                for p in 0..r {
                    let lp = l_row[p];
                    for q in 0..=p {
                        vals[sn_upd[u_idx] as usize] -= lp * dl_row[q];
                        u_idx += 1;
                    }
                }
            } else {
                for p in 0..r {
                    let lp = &l_row[p * w..(p + 1) * w];
                    for q in 0..=p {
                        let dlq = &dl_row[q * w..(q + 1) * w];
                        let mut dot = 0.0f64;
                        for j in 0..w {
                            dot += lp[j] * dlq[j];
                        }
                        vals[sn_upd[u_idx] as usize] -= dot;
                        u_idx += 1;
                    }
                }
            }
        }
    }

    Ok(d_inv)
}

#[inline]
fn num_threads_from(config: &ScreenConfig) -> usize {
    config.num_threads
}

#[inline]
fn resolve_num_threads(requested: usize, n_tasks: usize) -> usize {
    if n_tasks <= 1 {
        return 1;
    }
    let avail = if requested == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        requested
    };
    avail.clamp(1, n_tasks)
}

fn run_parallel_batches<W, T, FInit, FWork>(
    n_batches: usize,
    workers: usize,
    init_ws: FInit,
    work: FWork,
) -> Vec<Vec<T>>
where
    T: Send,
    FInit: Fn() -> W + Sync,
    FWork: Fn(usize, &mut W, &mut Vec<T>) + Sync,
{
    if workers <= 1 {
        let mut ws = init_ws();
        let mut out = Vec::new();
        for b in 0..n_batches {
            work(b, &mut ws, &mut out);
        }
        return vec![out];
    }

    let next_batch = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(scope.spawn(|| {
                let mut ws = init_ws();
                let mut out = Vec::new();
                loop {
                    let b = next_batch.fetch_add(1, AtomicOrdering::Relaxed);
                    if b >= n_batches {
                        break;
                    }
                    work(b, &mut ws, &mut out);
                }
                out
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("parallel batch worker panicked"))
            .collect()
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_screen_inputs(
    n_branches: usize,
    contingencies: &[usize],
    n_periods: usize,
    f_base: &[f64],
    q_base: Option<&[f64]>,
    s_max_ctg: &[f64],
    c_s: f64,
    dt: &[f64],
) -> Result<(), &'static str> {
    for &eb in contingencies {
        if eb >= n_branches {
            return Err("contingency branch index out of bounds");
        }
    }
    if s_max_ctg.len() != n_branches {
        return Err("s_max_ctg length mismatch");
    }
    if dt.len() != n_periods {
        return Err("dt length mismatch");
    }
    let expected = n_branches
        .checked_mul(n_periods)
        .ok_or("branch * period overflow")?;
    if f_base.len() != expected {
        return Err("f_base length mismatch (expected n_branches * n_periods)");
    }
    if let Some(qb) = q_base {
        if qb.len() != expected {
            return Err("q_base length mismatch (expected n_branches * n_periods)");
        }
    }
    if !c_s.is_finite() || c_s < 0.0 {
        return Err("c_s must be finite and >= 0");
    }
    for &d in dt {
        if !d.is_finite() || d < 0.0 {
            return Err("dt entries must be finite and >= 0");
        }
    }
    Ok(())
}

fn empty_screen_report(
    n_periods: usize,
    n_ctg: usize,
    contingencies: &[usize],
    branch_active: &[bool],
    is_bridge: &[bool],
) -> ScreenReport {
    let mut ctg_status = Vec::with_capacity(n_ctg);
    let mut n_islanding = 0usize;
    for &eb in contingencies {
        let st = if !branch_active[eb] {
            ContingencyStatus::Offline
        } else if is_bridge[eb] {
            n_islanding += 1;
            ContingencyStatus::Islanding
        } else {
            ContingencyStatus::Active
        };
        ctg_status.push(st);
    }
    ScreenReport {
        n_periods,
        n_contingencies: n_ctg,
        ctg_status,
        n_islanding,
        max_overload: vec![0.0; n_periods * n_ctg],
        sum_overload: vec![0.0; n_periods * n_ctg],
        penalty_cost: vec![0.0; n_periods * n_ctg],
        global_max_overload: 0.0,
        period_worst_penalty: vec![0.0; n_periods],
        period_avg_penalty: vec![0.0; n_periods],
        total_worst_penalty: 0.0,
        total_avg_penalty: 0.0,
        total_c3_penalty: 0.0,
        top_violations: Vec::new(),
    }
}

fn build_screening_precomp(
    n_branches: usize,
    branch_active: &[bool],
    n_periods: usize,
    f_base: &[f64],
    q_base: Option<&[f64]>,
    s_max_ctg: &[f64],
) -> ScreeningPrecomp {
    let has_q = q_base.is_some();
    let q_all = q_base.unwrap_or(&[]);
    let mut max_f_base_abs = vec![0.0f64; n_branches];
    let mut min_p_lim_safe = vec![f64::INFINITY; n_branches];
    let mut force_check = vec![false; n_branches];
    let mut p_lim_safe = vec![f64::INFINITY; n_branches * n_periods];
    let mut s_eff = vec![f64::INFINITY; n_branches * n_periods];
    let mut monitored_branches = Vec::with_capacity(n_branches);

    for e in 0..n_branches {
        let row_off = e * n_periods;
        let fe_row = &f_base[row_off..row_off + n_periods];
        let mut max_f = 0.0f64;
        for &v in fe_row {
            let a = v.abs();
            if a > max_f {
                max_f = a;
            }
        }
        max_f_base_abs[e] = max_f;

        if !branch_active[e] {
            continue;
        }
        let smax = s_max_ctg[e];
        if !smax.is_finite() {
            continue;
        }
        monitored_branches.push(e);
        if smax <= 0.0 {
            force_check[e] = true;
            min_p_lim_safe[e] = 0.0;
            for t in 0..n_periods {
                p_lim_safe[row_off + t] = 0.0;
                s_eff[row_off + t] = 0.0;
            }
            continue;
        }

        let mut min_pl = f64::INFINITY;
        let mut force = false;
        if has_q {
            let qe_row = &q_all[row_off..row_off + n_periods];
            let smax_sq = smax * smax;
            for t in 0..n_periods {
                let qa = qe_row[t].abs();
                if qa >= smax {
                    force = true;
                    p_lim_safe[row_off + t] = 0.0;
                    s_eff[row_off + t] = 0.0;
                    min_pl = 0.0;
                } else {
                    let eff = (smax_sq - qa * qa).max(0.0).sqrt();
                    let safe = (eff * (1.0 - 1e-11) - 1e-12).max(0.0);
                    s_eff[row_off + t] = eff;
                    p_lim_safe[row_off + t] = safe;
                    if safe < min_pl {
                        min_pl = safe;
                    }
                }
            }
        } else {
            let safe = (smax * (1.0 - 1e-11) - 1e-12).max(0.0);
            min_pl = safe;
            for t in 0..n_periods {
                s_eff[row_off + t] = smax;
                p_lim_safe[row_off + t] = safe;
            }
        }
        force_check[e] = force;
        min_p_lim_safe[e] = min_pl;
    }

    ScreeningPrecomp {
        n_periods,
        has_q,
        max_f_base_abs,
        min_p_lim_safe,
        force_check,
        p_lim_safe,
        s_eff,
        monitored_branches,
    }
}

#[allow(clippy::type_complexity)]
fn compute_base_overloads_for_offline(
    pre: &ScreeningPrecomp,
    f_base: &[f64],
    q_base: Option<&[f64]>,
    s_max_ctg: &[f64],
    config: &ScreenConfig,
) -> (Vec<f64>, Vec<f64>, Vec<(usize, usize, f64, f64, f64, f64)>) {
    let t_len = pre.n_periods;
    let mut max_ov = vec![0.0f64; t_len];
    let mut sum_ov = vec![0.0f64; t_len];
    let mut viols = Vec::new();
    let q_all = q_base.unwrap_or(&[]);

    for &e in &pre.monitored_branches {
        let smax = s_max_ctg[e];
        let row_off = e * t_len;
        for t in 0..t_len {
            let p = f_base[row_off + t];
            let s = if pre.has_q {
                p.hypot(q_all[row_off + t])
            } else {
                p.abs()
            };
            let over = s - smax;
            if over > 0.0 {
                if over > max_ov[t] {
                    max_ov[t] = over;
                }
                sum_ov[t] += over;
                if over > config.cut_tol {
                    viols.push((t, e, over, p, s, pre.s_eff[row_off + t]));
                }
            }
        }
    }
    (max_ov, sum_ov, viols)
}

#[allow(clippy::too_many_arguments)]
fn assemble_screen_report(
    n_periods: usize,
    n_ctg: usize,
    ctg_to_uid: &[usize],
    unique_status: &[ContingencyStatus],
    unique_max_ov: &[f64],
    unique_sum_ov: &[f64],
    c_s: f64,
    dt: &[f64],
    global_heap: BinaryHeap<MinHeapViolation>,
) -> ScreenReport {
    let mut ctg_status = Vec::with_capacity(n_ctg);
    let mut n_islanding = 0usize;
    for &uid in ctg_to_uid {
        let st = unique_status[uid];
        if st == ContingencyStatus::Islanding {
            n_islanding += 1;
        }
        ctg_status.push(st);
    }

    let mut max_overload = vec![0.0f64; n_periods * n_ctg];
    let mut sum_overload = vec![0.0f64; n_periods * n_ctg];
    let mut penalty_cost = vec![0.0f64; n_periods * n_ctg];
    let mut global_max_overload = 0.0f64;
    let mut period_worst_penalty = vec![0.0f64; n_periods];
    let mut period_avg_penalty = vec![0.0f64; n_periods];
    let inv_k = 1.0 / (n_ctg as f64);

    for t in 0..n_periods {
        let rate_t = c_s * dt[t];
        let mut worst_t = 0.0f64;
        let mut sum_pen_t = 0.0f64;
        for k in 0..n_ctg {
            let uid = ctg_to_uid[k];
            let m_ov = unique_max_ov[uid * n_periods + t];
            let s_ov = unique_sum_ov[uid * n_periods + t];
            let pen = rate_t * s_ov;
            let idx = t * n_ctg + k;
            max_overload[idx] = m_ov;
            sum_overload[idx] = s_ov;
            penalty_cost[idx] = pen;
            if m_ov > global_max_overload {
                global_max_overload = m_ov;
            }
            if pen > worst_t {
                worst_t = pen;
            }
            sum_pen_t += pen;
        }
        period_worst_penalty[t] = worst_t;
        period_avg_penalty[t] = sum_pen_t * inv_k;
    }

    let total_worst_penalty: f64 = period_worst_penalty.iter().sum();
    let total_avg_penalty: f64 = period_avg_penalty.iter().sum();
    let total_c3_penalty = total_worst_penalty + total_avg_penalty;

    let mut top_violations: Vec<LodfViolation> = global_heap.into_iter().map(|w| w.0).collect();
    top_violations.sort_by(|a, b| match b.overload.total_cmp(&a.overload) {
        Ordering::Equal => (a.period, a.contingency_idx, a.monitored_branch_idx).cmp(&(
            b.period,
            b.contingency_idx,
            b.monitored_branch_idx,
        )),
        ord => ord,
    });

    ScreenReport {
        n_periods,
        n_contingencies: n_ctg,
        ctg_status,
        n_islanding,
        max_overload,
        sum_overload,
        penalty_cost,
        global_max_overload,
        period_worst_penalty,
        period_avg_penalty,
        total_worst_penalty,
        total_avg_penalty,
        total_c3_penalty,
        top_violations,
    }
}

// ============================================================================
// Comprehensive Unit & Scaling Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Simple dense Gaussian elimination with partial pivoting for independent exact reference.
    fn dense_solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
        let n = b.len();
        for k in 0..n {
            let mut piv = k;
            let mut best = a[k][k].abs();
            for i in (k + 1)..n {
                let v = a[i][k].abs();
                if v > best {
                    best = v;
                    piv = i;
                }
            }
            assert!(best > 1e-12, "dense reference matrix singular at col {k}");
            a.swap(k, piv);
            b.swap(k, piv);
            let diag = a[k][k];
            for i in (k + 1)..n {
                let f = a[i][k] / diag;
                if f != 0.0 {
                    for j in k..n {
                        a[i][j] -= f * a[k][j];
                    }
                    b[i] -= f * b[k];
                }
            }
        }
        let mut x = vec![0.0; n];
        for k in (0..n).rev() {
            let mut s = b[k];
            for j in (k + 1)..n {
                s -= a[k][j] * x[j];
            }
            x[k] = s / a[k][k];
        }
        x
    }

    /// Build dense grounded DC B matrix (slack bus `slack` row/col grounded to identity).
    fn dense_dc_b(
        n: usize,
        ends: &[[usize; 2]],
        b_vec: &[f64],
        active: &[bool],
        slacks: &[bool],
    ) -> Vec<Vec<f64>> {
        let mut mat = vec![vec![0.0; n]; n];
        for (e, &[f, t]) in ends.iter().enumerate() {
            if !active[e] || f == t || b_vec[e] == 0.0 {
                continue;
            }
            let b = b_vec[e];
            if !slacks[f] {
                mat[f][f] += b;
            }
            if !slacks[t] {
                mat[t][t] += b;
            }
            if !slacks[f] && !slacks[t] {
                mat[f][t] -= b;
                mat[t][f] -= b;
            }
        }
        for i in 0..n {
            if slacks[i] {
                mat[i][i] = 1.0;
            }
        }
        mat
    }

    #[test]
    fn test_exact_lodf_and_ptdf_vs_dense_reference_with_parallel_and_phase_shifters() {
        // 12-bus meshed network with:
        // - Parallel branches (0--1 twice)
        // - Phase-shifting transformers (nonzero phi)
        // - A radial spur / bridge (10--11)
        // - An offline branch (2--9)
        let n = 12usize;
        let ends = vec![
            [0, 1], // 0: parallel 1
            [0, 1], // 1: parallel 2 (different b)
            [1, 2], // 2
            [2, 3], // 3
            [3, 4], // 4
            [4, 5], // 5
            [5, 0], // 6
            [1, 6], // 7: phase shifter
            [6, 7], // 8
            [7, 3], // 9
            [2, 8], // 10: phase shifter
            [8, 9], // 11
            [9, 4], // 12
            [6, 8], // 13
            [7, 10], // 14
            [9, 10], // 15
            [10, 11], // 16: radial bridge!
            [2, 9], // 17: offline!
        ];
        let branch_b = vec![
            10.0, 6.5, 8.0, 12.0, 7.5, 9.0, 11.0, 5.5, 14.0, 8.5, 6.0, 10.5, 9.5, 4.5, 7.0, 13.0,
            15.0, 8.0,
        ];
        let mut active = vec![true; ends.len()];
        active[17] = false;
        let mut phi = vec![0.0; ends.len()];
        phi[7] = 0.08;
        phi[10] = -0.05;

        let screener = DcLodfScreener::new(n, &ends, &branch_b, Some(&active), Some(0)).unwrap();
        assert_eq!(screener.n_components(), 1);
        assert!(screener.is_bridge(16));
        assert!(!screener.is_bridge(0));
        assert!(!screener.is_bridge(1));

        // Base-case injections (sum to 0)
        let p_inj = vec![
            1.8, -0.4, 0.3, -0.6, 0.5, -0.3, -0.2, 0.4, -0.5, -0.3, -0.4, -0.3,
        ];
        let (theta_base, f_base) = screener.solve_dc_flows(&p_inj, Some(&phi)).unwrap();

        let mut slacks = vec![false; n];
        slacks[0] = true;
        let b_dense = dense_dc_b(n, &ends, &branch_b, &active, &slacks);

        // Verify base DC flow against dense solve
        let mut rhs_base = p_inj.clone();
        for (e, &[f, t]) in ends.iter().enumerate() {
            if active[e] && phi[e] != 0.0 {
                rhs_base[f] += branch_b[e] * phi[e];
                rhs_base[t] -= branch_b[e] * phi[e];
            }
        }
        rhs_base[0] = 0.0;
        let theta_ref = dense_solve(b_dense.clone(), rhs_base);
        for i in 0..n {
            assert!(
                (theta_base[i] - theta_ref[i]).abs() < 1e-13,
                "theta mismatch at bus {i}: {} vs {}",
                theta_base[i],
                theta_ref[i]
            );
        }

        // Verify ALL contingencies (active, phase-shifter, parallel, bridge, offline)
        let all_ctgs: Vec<usize> = (0..ends.len()).collect();
        let cols = screener.compute_lodf_columns_parallel(&all_ctgs, 4).unwrap();

        for (k, col) in cols.iter().enumerate() {
            // Zero NaNs anywhere
            assert!(col.values.iter().all(|v| v.is_finite()));
            if k == 17 {
                assert_eq!(col.status, ContingencyStatus::Offline);
                assert!(col.values.iter().all(|&v| v == 0.0));
                continue;
            }
            if k == 16 {
                assert_eq!(col.status, ContingencyStatus::Islanding);
                assert_eq!(col.denom, 0.0);
                assert!(col.values.iter().all(|&v| v == 0.0));
                continue;
            }
            assert_eq!(col.status, ContingencyStatus::Active);
            assert!((col.values[k] + 1.0).abs() < 1e-14);

            // 1. Dense Sherman-Morrison LODF reference
            let [fk, tk] = ends[k];
            let mut r = vec![0.0; n];
            if !slacks[fk] {
                r[fk] = 1.0;
            }
            if !slacks[tk] {
                r[tk] -= 1.0;
            }
            let w_ref = dense_solve(b_dense.clone(), r);
            let xkk_ref = w_ref[fk] - w_ref[tk];
            let denom_ref = 1.0 - branch_b[k] * xkk_ref;
            assert!((col.x_kk - xkk_ref).abs() < 1e-13);
            assert!((col.denom - denom_ref).abs() < 1e-13);

            for e in 0..ends.len() {
                let expected = if !active[e] {
                    0.0
                } else if e == k {
                    -1.0
                } else {
                    let [fe, te] = ends[e];
                    branch_b[e] * (w_ref[fe] - w_ref[te]) / denom_ref
                };
                assert!(
                    (col.values[e] - expected).abs() < 1e-12,
                    "LODF[{e}, {k}] mismatch: {} vs {expected}",
                    col.values[e]
                );
            }

            // 2. Direct N-1 DC power flow re-solve (proving phase-shifter cancellation too!)
            let mut active_k = active.clone();
            active_k[k] = false;
            let b_k = dense_dc_b(n, &ends, &branch_b, &active_k, &slacks);
            let mut rhs_k = p_inj.clone();
            for (e, &[f, t]) in ends.iter().enumerate() {
                if active_k[e] && phi[e] != 0.0 {
                    rhs_k[f] += branch_b[e] * phi[e];
                    rhs_k[t] -= branch_b[e] * phi[e];
                }
            }
            rhs_k[0] = 0.0;
            let theta_k = dense_solve(b_k, rhs_k);
            for e in 0..ends.len() {
                let f_direct = if active_k[e] {
                    let [fe, te] = ends[e];
                    branch_b[e] * (theta_k[fe] - theta_k[te] - phi[e])
                } else {
                    0.0
                };
                let f_lodf = f_base[e] + col.values[e] * f_base[k];
                assert!(
                    (f_lodf - f_direct).abs() < 1e-12,
                    "Post-ctg flow mismatch on branch {e} under outage {k}: {f_lodf} vs {f_direct}"
                );
            }
        }

        // Verify PTDF transfer (e.g. HVDC link 1 -> 9)
        let ptdf = screener.compute_ptdf_transfer(1, 9).unwrap();
        let mut r_tr = vec![0.0; n];
        r_tr[1] = 1.0;
        r_tr[9] = -1.0;
        let w_tr = dense_solve(b_dense, r_tr);
        for e in 0..ends.len() {
            let expected = if active[e] {
                branch_b[e] * (w_tr[ends[e][0]] - w_tr[ends[e][1]])
            } else {
                0.0
            };
            assert!((ptdf[e] - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn test_multi_island_and_c3_screening_exact_parity_vs_bruteforce() {
        // Two disconnected 4-bus rings + 1 radial spur on island 2 (total 9 buses)
        let n = 9usize;
        let ends = vec![
            // Island 0: buses 0-1-2-3 ring + diagonal 0-2
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [0, 2],
            // Island 1: buses 4-5-6-7 ring + radial 7-8
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [7, 8], // bridge!
        ];
        let b_sr = vec![-10.0, -8.0, -12.0, -9.0, -6.0, -11.0, -7.0, -13.0, -10.0, -15.0];
        let screener = DcLodfScreener::from_series_b_sr(n, &ends, &b_sr, None, Some(0)).unwrap();
        assert_eq!(screener.n_components(), 2);
        assert!(screener.is_bridge(9));

        // Cross-island LODF must be identically zero
        let col0 = screener.compute_lodf_column(0).unwrap();
        for e in 5..10 {
            assert_eq!(col0.values[e], 0.0);
        }

        // Multi-period screening with reactive flows, duplicate contingency, and islanding contingency
        let t_len = 4usize;
        let ctgs = vec![0usize, 4, 5, 9, 0]; // includes bridge (9) and duplicate (0)
        let e_len = ends.len();
        let mut f_base = vec![0.0; e_len * t_len];
        let mut q_base = vec![0.0; e_len * t_len];
        for e in 0..e_len {
            for t in 0..t_len {
                let phase = ((e * 7 + t * 13) as f64).sin();
                f_base[e * t_len + t] = 0.85 * phase + 0.25 * ((t as f64) - 1.5);
                q_base[e * t_len + t] = 0.20 * ((e * 3 + t * 5) as f64).cos().abs();
            }
        }
        let s_max_ctg = vec![0.95, 0.90, 0.85, 1.10, 0.80, 0.95, 0.90, 1.00, 0.85, 1.20];
        let c_s = 1000.0;
        let dt = vec![1.0, 0.5, 2.0, 1.0];

        let cfg1 = ScreenConfig {
            top_m: 15,
            cut_tol: 1e-9,
            min_cut_lodf: 0.0,
            num_threads: 1,
        };
        let cfg4 = ScreenConfig {
            num_threads: 4,
            ..cfg1
        };

        let rep1 = screener
            .screen_multi_period(&ctgs, t_len, &f_base, Some(&q_base), &s_max_ctg, c_s, &dt, &cfg1)
            .unwrap();
        let rep4 = screener
            .screen_multi_period(&ctgs, t_len, &f_base, Some(&q_base), &s_max_ctg, c_s, &dt, &cfg4)
            .unwrap();

        // Deterministic parity across thread counts
        assert_eq!(rep1.n_islanding, 1);
        assert_eq!(rep1.ctg_status, rep4.ctg_status);
        assert_eq!(rep1.top_violations, rep4.top_violations);
        assert_eq!(rep1.max_overload, rep4.max_overload);
        assert_eq!(rep1.penalty_cost, rep4.penalty_cost);

        // Brute-force exact reference using dense LODF columns
        let cols = screener.compute_lodf_columns_parallel(&ctgs, 1).unwrap();
        let mut all_viols = Vec::new();
        for t in 0..t_len {
            let mut worst_p = 0.0f64;
            let mut sum_p = 0.0f64;
            for (k, &eb) in ctgs.iter().enumerate() {
                let mut m_ov = 0.0f64;
                let mut s_ov = 0.0f64;
                if cols[k].status == ContingencyStatus::Active {
                    for e in 0..e_len {
                        if e == eb {
                            continue;
                        }
                        let lodf = cols[k].values[e];
                        let p_post = f_base[e * t_len + t] + lodf * f_base[eb * t_len + t];
                        let q = q_base[e * t_len + t];
                        let s_post = p_post.hypot(q);
                        let over = s_post - s_max_ctg[e];
                        if over > 0.0 {
                            m_ov = m_ov.max(over);
                            s_ov += over;
                            if over > cfg1.cut_tol {
                                let seff = (s_max_ctg[e] * s_max_ctg[e] - q * q).max(0.0).sqrt();
                                all_viols.push(LodfViolation {
                                    period: t,
                                    contingency_idx: k,
                                    out_branch: eb,
                                    monitored_branch_idx: e,
                                    lodf_val: lodf,
                                    overload: over,
                                    p_post,
                                    s_post,
                                    s_eff_ctg: seff,
                                });
                            }
                        }
                    }
                }
                let pen = c_s * dt[t] * s_ov;
                let idx = t * ctgs.len() + k;
                assert!((rep1.max_overload[idx] - m_ov).abs() < 1e-12);
                assert!((rep1.sum_overload[idx] - s_ov).abs() < 1e-12);
                assert!((rep1.penalty_cost[idx] - pen).abs() < 1e-9);
                worst_p = worst_p.max(pen);
                sum_p += pen;
            }
            assert!((rep1.period_worst_penalty[t] - worst_p).abs() < 1e-9);
            assert!((rep1.period_avg_penalty[t] - sum_p / (ctgs.len() as f64)).abs() < 1e-9);
        }

        all_viols.sort_by(|a, b| match b.overload.total_cmp(&a.overload) {
            Ordering::Equal => (a.period, a.contingency_idx, a.monitored_branch_idx).cmp(&(
                b.period,
                b.contingency_idx,
                b.monitored_branch_idx,
            )),
            ord => ord,
        });
        all_viols.truncate(cfg1.top_m);
        assert!(!all_viols.is_empty(), "expected non-trivial violations");
        assert_eq!(rep1.top_violations.len(), all_viols.len());
        for (a, b) in rep1.top_violations.iter().zip(all_viols.iter()) {
            assert_eq!(a.period, b.period);
            assert_eq!(a.contingency_idx, b.contingency_idx);
            assert_eq!(a.monitored_branch_idx, b.monitored_branch_idx);
            assert!((a.overload - b.overload).abs() < 1e-12);
            assert!((a.lodf_val - b.lodf_val).abs() < 1e-12);
            assert!((a.s_eff_ctg - b.s_eff_ctg).abs() < 1e-12);
        }

        // Also verify SparseLodfMatrix with drop_tol = 0.0 matches exact screener bit-for-bit
        let sparse = screener.build_sparse_lodf(&ctgs, 0.0, 2).unwrap();
        let rep_sp = sparse
            .screen_multi_period(t_len, &f_base, Some(&q_base), &s_max_ctg, c_s, &dt, &cfg4)
            .unwrap();
        assert!((rep_sp.total_c3_penalty - rep1.total_c3_penalty).abs() < 1e-9);
        assert_eq!(rep_sp.top_violations.len(), rep1.top_violations.len());
        for (a, b) in rep_sp.top_violations.iter().zip(rep1.top_violations.iter()) {
            assert_eq!(a.period, b.period);
            assert_eq!(a.contingency_idx, b.contingency_idx);
            assert_eq!(a.monitored_branch_idx, b.monitored_branch_idx);
            assert!((a.overload - b.overload).abs() < 1e-12);
        }
        assert_eq!(screener.bus_component(0), screener.bus_component(3));
        assert_ne!(screener.bus_component(0), screener.bus_component(4));
    }

    #[test]
    fn test_numerical_near_islanding_active_only_and_edge_cases() {
        // 3-bus triangle where branch 2 has tiny susceptance 1e-10 (technically 2-connected,
        // NOT a Tarjan bridge, yet outaging branch 0 gives 1 - b_0 * x_00 ~ 1e-11 <= island_tol).
        let ends = vec![[0, 1], [1, 2], [0, 2], [1, 1]]; // branch 3 is a self-loop
        let branch_b = vec![10.0, 10.0, 1e-10, 5.0];
        let screener = DcLodfScreener::new(3, &ends, &branch_b, None, Some(0)).unwrap();
        assert!(!screener.is_bridge(0));

        // Numerical denominator guard catches near-islanding cleanly without NaNs or Inf!
        let col0 = screener.compute_lodf_column(0).unwrap();
        assert_eq!(col0.status, ContingencyStatus::Islanding);
        assert_eq!(col0.denom, 0.0);
        assert!(col0.values.iter().all(|&v| v == 0.0));

        // Self-loop classified as Offline
        let col3 = screener.compute_lodf_column(3).unwrap();
        assert_eq!(col3.status, ContingencyStatus::Offline);

        // Active-flow-only single-period screening (q_base = None) + unmonitored branch (INFINITY)
        let ends_ring = vec![[0, 1], [1, 2], [2, 0]];
        let b_ring = vec![10.0, 10.0, 10.0];
        let sc_ring = DcLodfScreener::new(3, &ends_ring, &b_ring, None, Some(0)).unwrap();
        let f_base = vec![0.8, -0.4, -0.4];
        let s_max_ctg = vec![1.05, 1.0, f64::INFINITY]; // branch 2 unmonitored; branch 1 tighter than branch 0
        let cfg = ScreenConfig {
            top_m: 10,
            cut_tol: 1e-9,
            min_cut_lodf: 0.0,
            num_threads: 2,
        };
        let rep = sc_ring
            .screen_single_period(&[0, 1], &f_base, None, &s_max_ctg, 500.0, 1.0, &cfg)
            .unwrap();
        // Outaging branch 0 (0->1, f=0.8) shifts 100% of its flow around 0->2->1 (opposite to 1->2):
        // LODF[1, 0] = -1.0 => p_post[1] = -0.4 + (-1.0)*0.8 = -1.2 => |p_post| = 1.2 => overload = 0.2!
        // Outaging branch 1 (f=-0.4) gives p_post[0] = 1.2 => overload = 0.15 (strictly smaller).
        // Branch 2 is unmonitored (INFINITY) => 0 overload.
        assert!((rep.max_overload[0] - 0.2).abs() < 1e-12);
        assert!((rep.max_overload[1] - 0.15).abs() < 1e-12);
        assert!((rep.penalty_cost[0] - 100.0).abs() < 1e-10);
        assert_eq!(rep.top_violations.len(), 2);
        assert_eq!(rep.top_violations[0].contingency_idx, 0);
        assert_eq!(rep.top_violations[0].monitored_branch_idx, 1);
        assert!((rep.top_violations[0].lodf_val + 1.0).abs() < 1e-12);
        assert!((rep.top_violations[0].s_eff_ctg - 1.0).abs() < 1e-12);

        // Empty contingency list and out-of-bounds error handling
        let rep_empty = sc_ring
            .screen_single_period(&[], &f_base, None, &s_max_ctg, 500.0, 1.0, &cfg)
            .unwrap();
        assert_eq!(rep_empty.n_contingencies, 0);
        assert_eq!(rep_empty.total_c3_penalty, 0.0);
        assert!(sc_ring.compute_lodf_column(99).is_err());

        // Series-compensated capacitive branch (negative b_e) still matches dense reference
        let ends_cap = vec![[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]];
        let b_cap = vec![10.0, 12.0, 8.0, 9.0, -1.5]; // branch 4 is capacitive
        let sc_cap = DcLodfScreener::new(4, &ends_cap, &b_cap, None, Some(0)).unwrap();
        let col_cap = sc_cap.compute_lodf_column(0).unwrap();
        assert_eq!(col_cap.status, ContingencyStatus::Active);
        let slacks = vec![true, false, false, false];
        let active = vec![true; 5];
        let b_dense = dense_dc_b(4, &ends_cap, &b_cap, &active, &slacks);
        let w_ref = dense_solve(b_dense, vec![0.0, -1.0, 0.0, 0.0]);
        let denom_ref = 1.0 - b_cap[0] * (w_ref[0] - w_ref[1]);
        for e in 1..5 {
            let expected = b_cap[e] * (w_ref[ends_cap[e][0]] - w_ref[ends_cap[e][1]]) / denom_ref;
            assert!((col_cap.values[e] - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn test_synthetic_20k_bus_2k_contingency_scaling_benchmark() {
        // Synthetic 20,000-bus utility-scale grid:
        // 19,800 buses on a 110 x 180 mesh + 200 radial spur buses = 20,000 buses, ~39,710 branches!
        let rows = 110usize;
        let cols = 180usize;
        let mesh_n = rows * cols; // 19,800
        let spurs = 200usize;
        let n_buses = mesh_n + spurs; // 20,000

        let mut ends: Vec<[usize; 2]> = Vec::with_capacity(mesh_n * 2 + spurs);
        let mut branch_b: Vec<f64> = Vec::with_capacity(mesh_n * 2 + spurs);

        // Simple deterministic LCG for realistic varied susceptances (5.0 .. 25.0)
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut next_u = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };

        for r in 0..rows {
            for c in 0..cols {
                let u = r * cols + c;
                if c + 1 < cols {
                    ends.push([u, u + 1]);
                    branch_b.push(5.0 + 20.0 * next_u());
                }
                if r + 1 < rows {
                    ends.push([u, u + cols]);
                    branch_b.push(5.0 + 20.0 * next_u());
                }
            }
        }
        // Add 200 radial spurs (bridges) attached across the mesh
        for s in 0..spurs {
            let attach = (s * 97) % mesh_n;
            ends.push([attach, mesh_n + s]);
            branch_b.push(10.0 + 5.0 * next_u());
        }

        let n_branches = ends.len();
        let t0 = Instant::now();
        let screener = DcLodfScreener::new(n_buses, &ends, &branch_b, None, Some(0)).unwrap();
        let build_ms = t0.elapsed().as_secs_f64() * 1e3;

        // Pick 2,000 contingencies spanning mesh lines + 20 radial bridges
        let n_ctg = 2_000usize;
        let mut ctgs = Vec::with_capacity(n_ctg);
        let mesh_branches = n_branches - spurs;
        for i in 0..(n_ctg - 20) {
            ctgs.push((i * 19) % mesh_branches);
        }
        for i in 0..20 {
            ctgs.push(mesh_branches + i);
        }

        // Realistic 24-period base flows & reactive flows with ~1-2% heavily loaded corridors
        let n_periods = 24usize;
        let mut f_base = vec![0.0f64; n_branches * n_periods];
        let mut q_base = vec![0.0f64; n_branches * n_periods];
        let mut s_max_ctg = vec![1.0f64; n_branches];

        for e in 0..n_branches {
            let hot = (e % 67) == 0;
            let base_scale = if hot { 0.88 } else { 0.42 };
            let limit = if hot { 0.92 } else { 1.10 };
            s_max_ctg[e] = limit;
            let base_dir = if next_u() < 0.5 { 1.0 } else { -1.0 };
            for t in 0..n_periods {
                let diurnal = 0.7 + 0.35 * ((t as f64) * 0.26).sin();
                f_base[e * n_periods + t] = base_dir * base_scale * diurnal;
                q_base[e * n_periods + t] = 0.12 * diurnal;
            }
        }

        let dt = vec![1.0f64; n_periods];
        let cfg = ScreenConfig {
            top_m: 100,
            cut_tol: 1e-4,
            min_cut_lodf: 1e-3,
            num_threads: 0,
        };

        let t1 = Instant::now();
        let report = screener
            .screen_multi_period(
                &ctgs,
                n_periods,
                &f_base,
                Some(&q_base),
                &s_max_ctg,
                1000.0,
                &dt,
                &cfg,
            )
            .unwrap();
        let screen_ms = t1.elapsed().as_secs_f64() * 1e3;
        let total_ms = build_ms + screen_ms;

        eprintln!(
            "[20k-bus LODF bench] N={n_buses}, E={n_branches}, nnz(L)={}, K={n_ctg}, T={n_periods} | \
             build+factor={build_ms:.1} ms, screen={screen_ms:.1} ms, total={total_ms:.1} ms | \
             islanding={}, top_viols={}, max_ov={:.4}, c3_pen={:.1}",
            screener.factor_nnz(),
            report.n_islanding,
            report.top_violations.len(),
            report.global_max_overload,
            report.total_c3_penalty
        );

        assert_eq!(report.n_islanding, 20);
        assert!(report.global_max_overload > 0.0, "expected active N-1 overloads");
        assert!(report.total_c3_penalty > 0.0);
        assert!(!report.top_violations.is_empty());
        assert!(report.top_violations.iter().all(|v| v.overload.is_finite() && v.lodf_val.is_finite()));

        // Spot-check top-5 violations against independent single-column compute_lodf_column
        for v in report.top_violations.iter().take(5) {
            let col = screener.compute_lodf_column(v.out_branch).unwrap();
            assert_eq!(col.status, ContingencyStatus::Active);
            let lodf_ref = col.values[v.monitored_branch_idx];
            assert!((lodf_ref - v.lodf_val).abs() < 1e-13);
            let p_ref = f_base[v.monitored_branch_idx * n_periods + v.period]
                + lodf_ref * f_base[v.out_branch * n_periods + v.period];
            let s_ref = p_ref.hypot(q_base[v.monitored_branch_idx * n_periods + v.period]);
            let ov_ref = s_ref - s_max_ctg[v.monitored_branch_idx];
            assert!((ov_ref - v.overload).abs() < 1e-12);
        }

        // Also benchmark cached sparse LODF re-screening (drop_tol = 1e-3) for iterative UC-MILP loops
        let t2 = Instant::now();
        let sp = screener.build_sparse_lodf(&ctgs, 1e-3, 0).unwrap();
        let sp_build_ms = t2.elapsed().as_secs_f64() * 1e3;
        let t3 = Instant::now();
        let sp_rep = sp
            .screen_multi_period(n_periods, &f_base, Some(&q_base), &s_max_ctg, 1000.0, &dt, &cfg)
            .unwrap();
        let sp_screen_ms = t3.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[20k-bus SparseLODF cache] nnz={} (avg {:.1}/ctg) | build={sp_build_ms:.1} ms, rescreen={sp_screen_ms:.1} ms | max_ov={:.4}",
            sp.nnz(),
            (sp.nnz() as f64) / (n_ctg as f64),
            sp_rep.global_max_overload
        );
        assert!((sp_rep.global_max_overload - report.global_max_overload).abs() < 1e-3);
    }
}
