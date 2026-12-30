//! `native-grid-scopf`: zero-rebuild Batched SIMD N-1 contingency engine (`batch_n1`),
//! exact coupled Block-Arrowhead Schur preventive/corrective AC-SCOPF (`arrowhead`),
//! and parallel sparse DC-B-matrix + LODF/PTDF N-1 contingency screener (`lodf`).

pub mod arrowhead;
pub mod batch_n1;
#[cfg(feature = "native-hsl")]
mod fallback;
pub mod lodf;

pub use arrowhead::{
    create_arrowhead_scopf, destroy_arrowhead_scopf, solve_arrowhead_scopf, ArrowheadScopf,
};
pub use batch_n1::{
    batch_connected_components, batch_create, batch_destroy, batch_exec_create, batch_exec_destroy,
    batch_order, batch_solve_base, batch_solve_n1, batch_stats, BatchExecutor, SharedModel,
};
pub use lodf::{
    BranchLeverage, ContingencyStatus, DcLodfScreener, LodfColumn, LodfViolation, ScreenConfig, ScreenReport,
    SparseLodfMatrix, DEFAULT_ISLAND_TOL,
};

/// Batch N-1 execution mode.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum BatchMode {
    Scalar = 0,
    Simd4 = 1,
    Simd8 = 2,
    Auto = 3,
}

#[cfg(test)]
mod tests {
    use super::*;
    use native_grid_core::BranchAdmittance;

    #[test]
    fn test_arrowhead_preventive_and_corrective_3bus() {
        // 3-bus ring: dropping any single branch leaves a 2-branch connected path.
        let ends = vec![[0usize, 1], [1, 2], [0, 2]];
        let y = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let rate_sq = 1.5_f64 * 1.5_f64;
        let lines = vec![y.to_line_row(rate_sq); 3];
        let ang_bounds = vec![[-1.0_f64, 1.0]; 3];
        let buses = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let gens = vec![
            [0.0, 0.0, 2.5, -1.5, 1.5, 0.05, 0.50],
            [1.0, 0.0, 2.5, -1.5, 1.5, 0.10, 1.00],
        ];
        let load = vec![[0.0, 0.0], [0.2, 0.05], [0.9, 0.20]];
        let outages = vec![0i64, 1i64]; // drop branch 0, branch 1

        // Preventive coupling on non-slack gen 1 (delta = 0)
        let cpl_gens = vec![1usize];
        let cpl_deltas_prev = vec![0.0_f64];
        let ptr_p = unsafe {
            create_arrowhead_scopf(
                3, 3, 2, outages.len(),
                ends.as_ptr(), buses.as_ptr(), lines.as_ptr(), ang_bounds.as_ptr(),
                gens.as_ptr(), load.as_ptr(), outages.as_ptr(), 1.0,
                cpl_gens.len(), cpl_gens.as_ptr(), cpl_deltas_prev.as_ptr(), 2,
            )
        };
        assert!(!ptr_p.is_null());
        let n_scen = 1 + outages.len();
        let tot_edges = 3 + 2 * 2;
        let mut bus_out = vec![[0.0; 6]; n_scen * 3];
        let mut gen_out = vec![[0.0; 4]; n_scen * 2];
        let mut th_out = vec![[0.0; 2]; tot_edges];
        let mut ang_out = vec![0.0; tot_edges];
        let mut ramp_out = vec![0.0; outages.len() * cpl_gens.len()];
        let mut timing = [0.0; 7];
        let it_p = unsafe {
            solve_arrowhead_scopf(
                ptr_p, 150, 1e-7,
                bus_out.as_mut_ptr(), gen_out.as_mut_ptr(), th_out.as_mut_ptr(),
                ang_out.as_mut_ptr(), ramp_out.as_mut_ptr(), timing.as_mut_ptr(),
            )
        };
        unsafe { destroy_arrowhead_scopf(ptr_p) };
        assert!(it_p >= 0, "preventive 3-bus failed: {it_p}");
        // Preventive constraint: Pg_k[1] == Pg_0[1] across contingencies
        let pg0 = gen_out[1][0];
        for k in 1..n_scen {
            assert!((gen_out[k * 2 + 1][0] - pg0).abs() < 1e-6);
        }

        // Corrective coupling on both gens with delta = 0.25
        let cpl_gens_c = vec![0usize, 1usize];
        let cpl_deltas_corr = vec![0.25_f64, 0.25_f64];
        let ptr_c = unsafe {
            create_arrowhead_scopf(
                3, 3, 2, outages.len(),
                ends.as_ptr(), buses.as_ptr(), lines.as_ptr(), ang_bounds.as_ptr(),
                gens.as_ptr(), load.as_ptr(), outages.as_ptr(), 1.0,
                cpl_gens_c.len(), cpl_gens_c.as_ptr(), cpl_deltas_corr.as_ptr(), 2,
            )
        };
        assert!(!ptr_c.is_null());
        let mut ramp_out_c = vec![0.0; outages.len() * cpl_gens_c.len()];
        let it_c = unsafe {
            solve_arrowhead_scopf(
                ptr_c, 150, 1e-7,
                bus_out.as_mut_ptr(), gen_out.as_mut_ptr(), th_out.as_mut_ptr(),
                ang_out.as_mut_ptr(), ramp_out_c.as_mut_ptr(), timing.as_mut_ptr(),
            )
        };
        unsafe { destroy_arrowhead_scopf(ptr_c) };
        assert!(it_c >= 0, "corrective 3-bus failed: {it_c}");
        for k in 1..n_scen {
            for c in 0..2 {
                assert!((gen_out[k * 2 + c][0] - gen_out[c][0]).abs() <= 0.25 + 1e-6);
            }
        }
    }
}
