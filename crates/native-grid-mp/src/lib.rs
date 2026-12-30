//! `native-grid-mp`: pure-Rust zero-cancellation SPD `MP-BlockTridiag` multi-period
//! time-coupled AC-OPF + BESS + generator-ramp solver.

pub mod tridiag;

pub use native_grid_core::types::{M, V, ZERO_M, ZERO_V};
pub use tridiag::{
    mp_create, mp_destroy, mp_get_bus_pq_slacks, mp_get_energy_window_state, mp_get_hvdc_state,
    mp_get_thermal_slacks, mp_num_ramps, mp_order, mp_set_bus_period_shunts, mp_set_bus_pq_soft,
    mp_set_deadline_s, mp_set_dt_periods, mp_set_energy_windows, mp_set_gen_period_bounds,
    mp_set_hvdc, mp_set_hvdc_state, mp_set_lines_period, mp_set_ramp_asymmetric,
    mp_set_thermal_soft, mp_solve, mp_solve_anchor, mp_transformer_start, mp_warmstart_decoupled,
    MpGrid,
};

#[cfg(test)]
mod tests {
    use super::*;
    use native_grid_core::BranchAdmittance;

    #[test]
    fn test_mp_block_tridiag_3bus_4periods_with_bess_and_ramps() {
        let t_len = 4usize;
        let dt = 1.0_f64;
        let n = 3usize;
        let m = 3usize;
        let g = 2usize;
        let ns = 1usize;

        let raw_ends = vec![[0usize, 1], [1, 2], [0, 2]];
        let mut rank = vec![0usize; n];
        unsafe { mp_order(n, m, raw_ends.as_ptr(), rank.as_mut_ptr()) };
        let mut order = vec![0usize; n];
        for (o, &r) in rank.iter().enumerate() {
            order[r] = o;
        }
        let ends_r: Vec<[usize; 2]> = raw_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let y = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let lines = vec![y.to_line_row(2.25); m];

        let raw_buses = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| raw_buses[o]).collect();

        // Gen rows: [bus_ranked, pmin, pmax, qmin, qmax, c2_n, c1_n, ramp_limit]
        let gens = vec![
            [rank[0] as f64, 0.0, 2.0, -1.0, 1.0, 0.05, 0.40, 0.20],
            [rank[1] as f64, 0.0, 2.0, -1.0, 1.0, 0.12, 0.90, 0.30],
        ];
        // BESS at bus 2: [bus_ranked, pc_max, pd_max, e_min, e_max, e_init, e_final_min, eta_c, eta_d, c2, c1]
        let bess = vec![[rank[2] as f64, 0.20, 0.20, 0.08, 0.72, 0.40, 0.40, 0.95, 0.95, 1e-4, 1e-5]];

        let ptr = unsafe {
            mp_create(
                t_len, dt, n, m, g, ns,
                ends_r.as_ptr(), buses_r.as_ptr(), lines.as_ptr(), gens.as_ptr(), bess.as_ptr(),
            )
        };
        assert!(!ptr.is_null());

        let mults = [0.75, 1.00, 1.20, 0.85];
        let mut load = vec![[0.0; 2]; t_len * n];
        for t in 0..t_len {
            let raw_l = [[0.0, 0.0], [0.2 * mults[t], 0.05 * mults[t]], [0.8 * mults[t], 0.20 * mults[t]]];
            for r in 0..n {
                load[t * n + r] = raw_l[order[r]];
            }
        }
        let mut bus = vec![[1.0, 0.0, -0.3, 0.0, 0.0, 0.0]; t_len * n];
        let mut gen = vec![[0.5, 0.1, 0.0, 0.0]; t_len * g];
        let mut thermal = vec![[0.0; 2]; t_len * m];
        let mut ang_lim = vec![[-1.0, 1.0, 0.0]; t_len * m];
        let mut bess_st = vec![[0.02, 0.02, 0.40, 0.0, 0.0, 0.0, 0.0]; t_len * ns];
        let mut nu_ramp = vec![0.0; (t_len - 1) * 2];
        let mut trace = vec![f64::NAN; 201];

        let anc = unsafe {
            mp_solve_anchor(
                ptr, 0, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(),
                thermal.as_mut_ptr(), ang_lim.as_mut_ptr(), 1e-4, 80,
            )
        };
        assert_eq!(anc, 1);

        let iters = unsafe {
            mp_solve(
                ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(),
                thermal.as_mut_ptr(), ang_lim.as_mut_ptr(),
                bess_st.as_mut_ptr(), nu_ramp.as_mut_ptr(),
                200, 1e-6, 1e-6, 0.2, trace.as_mut_ptr(), 0,
            )
        };
        unsafe { mp_destroy(ptr) };
        assert!(iters >= 0, "MP-BlockTridiag 3-bus failed: {iters}");

        // Verify ramp constraints and BESS SoC dynamics
        for t in 0..(t_len - 1) {
            let dp0 = (gen[(t + 1) * g][0] - gen[t * g][0]).abs();
            let dp1 = (gen[(t + 1) * g + 1][0] - gen[t * g + 1][0]).abs();
            assert!(dp0 <= 0.20 + 1e-5, "gen0 ramp viol {dp0}");
            assert!(dp1 <= 0.30 + 1e-5, "gen1 ramp viol {dp1}");
        }
        let mut e_prev = 0.40;
        for t in 0..t_len {
            let [pc, pd, e_cur, _, _, _, _] = bess_st[t];
            let e_exp = e_prev + dt * (0.95 * pc - pd / 0.95);
            assert!((e_cur - e_exp).abs() < 1e-6, "SoC balance mismatch at t={t}");
            assert!(e_cur >= 0.08 - 1e-6 && e_cur <= 0.72 + 1e-6);
            e_prev = e_cur;
        }
        assert!(e_prev >= 0.40 - 1e-6, "final SoC below e_final_min");
    }

    #[test]
    fn test_elastic_bus_pq_and_thermal_soft_kkt() {
        let t_len = 3usize;
        let dt = 1.0_f64;
        let n = 3usize;
        let m = 3usize;
        let g = 2usize;

        let raw_ends = vec![[0usize, 1], [1, 2], [0, 2]];
        let mut rank = vec![0usize; n];
        unsafe { mp_order(n, m, raw_ends.as_ptr(), rank.as_mut_ptr()) };
        let mut order = vec![0usize; n];
        for (o, &r) in rank.iter().enumerate() { order[r] = o; }
        let ends_r: Vec<[usize; 2]> = raw_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let y = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let lines = vec![y.to_line_row(4.0); m];

        let raw_buses = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| raw_buses[o]).collect();
        let gens = vec![
            [rank[0] as f64, 0.0, 0.8, -0.3, 0.3, 0.05, 0.40, 0.60],
            [rank[1] as f64, 0.0, 0.6, -0.2, 0.2, 0.10, 0.90, 0.60],
        ];

        let ptr = unsafe {
            mp_create(
                t_len, dt, n, m, g, 0,
                ends_r.as_ptr(), buses_r.as_ptr(), lines.as_ptr(), gens.as_ptr(), std::ptr::null(),
            )
        };
        assert!(!ptr.is_null());

        // Period 0: feasible; Period 1: P/Q load exceeds max gen capacity (1.4 P, 0.5 Q);
        // Period 2: tight thermal limit on branch 2 (0-2) forces elastic thermal slack.
        let mut lines_t = vec![y.to_line_row(4.0); t_len * m];
        lines_t[2 * m + 2] = y.to_line_row(0.09); // r_base = 0.30 on branch (0, 2) at t=2
        lines_t[2 * m + 0] = y.to_line_row(0.09); // r_base = 0.30 on branch (0, 1) at t=2
        assert_eq!(unsafe { mp_set_lines_period(ptr, lines_t.as_ptr()) }, 0);

        // Bus P/Q soft config: bus 2 has 1-tier C3 (w=0, c_p=50, c_q=30), bus 1 has 2-tier (w=0.1, c1=20, c2=80)
        let mut pq_cfg = vec![[0.0, f64::INFINITY, f64::INFINITY, 0.0, f64::INFINITY, f64::INFINITY]; t_len * n];
        for t in 0..t_len {
            pq_cfg[t * n + rank[1]] = [0.10, 20.0, 80.0, 0.05, 15.0, 40.0];
            pq_cfg[t * n + rank[2]] = [0.0, 50.0, 50.0, 0.0, 30.0, 30.0];
        }
        assert_eq!(unsafe { mp_set_bus_pq_soft(ptr, pq_cfg.as_ptr()) }, 0);

        // 2-tier thermal TCRP on all branches at all periods
        let th_cfg = vec![[0.05, 15.0, 60.0]; t_len * m];
        assert_eq!(unsafe { mp_set_thermal_soft(ptr, th_cfg.as_ptr()) }, 0);

        let mut load = vec![[0.0; 2]; t_len * n];
        let raw_loads = [
            [[0.0, 0.0], [0.20, 0.05], [0.50, 0.10]], // t=0 feasible
            [[0.0, 0.0], [0.35, 0.15], [1.60, 0.70]], // t=1 infeasible P & Q
            [[0.0, 0.0], [0.10, 0.02], [0.95, 0.15]], // t=2 congested lines -> thermal slack
        ];
        for t in 0..t_len {
            for r in 0..n { load[t * n + r] = raw_loads[t][order[r]]; }
        }

        let mut bus = vec![[1.0, 0.0, -1.0, 0.0, 0.0, 0.0]; t_len * n];
        let mut gen = vec![[0.4, 0.05, 0.0, 0.0]; t_len * g];
        let mut thermal = vec![[0.0; 2]; t_len * m];
        let mut ang_lim = vec![[-1.0, 1.0, 0.0]; t_len * m];
        let mut nu_ramp = vec![0.0; (t_len - 1) * 2];
        let mut trace = vec![f64::NAN; 251];

        assert_eq!(
            unsafe {
                mp_solve_anchor(
                    ptr, 0, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(),
                    thermal.as_mut_ptr(), ang_lim.as_mut_ptr(), 1e-5, 80,
                )
            },
            1
        );
        let iters = unsafe {
            mp_solve(
                ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(),
                thermal.as_mut_ptr(), ang_lim.as_mut_ptr(),
                std::ptr::null_mut(), nu_ramp.as_mut_ptr(),
                250, 1e-6, 1e-10, 0.2, trace.as_mut_ptr(), 0,
            )
        };
        assert!(iters >= 0, "elastic bus PQ + thermal soft failed: {iters}");
        assert!(trace[iters as usize] < 1e-10, "KKT residual {:.3e}", trace[iters as usize]);

        let mut pq_slacks = vec![[0.0; 16]; t_len * n];
        let mut th_slacks = vec![[0.0; 4]; t_len * m];
        assert_eq!(unsafe { mp_get_bus_pq_slacks(ptr, pq_slacks.as_mut_ptr()) }, 0);
        assert_eq!(unsafe { mp_get_thermal_slacks(ptr, th_slacks.as_mut_ptr()) }, 0);
        unsafe { mp_destroy(ptr) };

        // t=0: feasible -> all P/Q slacks ~ 0
        for r in 0..n {
            let s = pq_slacks[r];
            assert!(s[0] + s[1] + s[2] + s[3] < 1e-7, "unexpected P slack at t=0: {s:?}");
            assert!(s[8] + s[9] + s[10] + s[11] < 1e-7, "unexpected Q slack at t=0: {s:?}");
        }
        // t=1: bus 2 deficit active -> exact LMP clamping lp = -50, lq = -30
        let b2_t1 = bus[1 * n + rank[2]];
        let s2_t1 = pq_slacks[1 * n + rank[2]];
        assert!(s2_t1[1] > 0.2, "expected active bus 2 P deficit, got {}", s2_t1[1]);
        assert!(s2_t1[9] > 0.1, "expected active bus 2 Q deficit, got {}", s2_t1[9]);
        assert!((b2_t1[2] + 50.0).abs() < 1e-6, "expected lp=-50, got {}", b2_t1[2]);
        assert!((b2_t1[3] + 30.0).abs() < 1e-6, "expected lq=-30, got {}", b2_t1[3]);

        // t=2: tight lines at bus 0 force positive thermal slack on branch (0,2) or (0,1)
        let th_s_sum = th_slacks[2 * m + 0][0] + th_slacks[2 * m + 0][1]
            + th_slacks[2 * m + 2][0] + th_slacks[2 * m + 2][1];
        assert!(th_s_sum > 0.01, "expected positive elastic thermal slack at t=2, got {th_s_sum}");
    }

    #[test]
    fn test_hvdc_parallel_two_island_lossy_and_mva_kkt() {
        let y = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);

        // --- Subtest A: 3-bus AC + parallel lossless C3 HVDC (0 -> 2) binding at p_max = 0.45 ---
        {
            let (t_len, n, m, g) = (4usize, 3usize, 3usize, 2usize);
            let raw_ends = vec![[0usize, 1], [1, 2], [0, 2]];
            let mut rank = vec![0usize; n];
            unsafe { mp_order(n, m, raw_ends.as_ptr(), rank.as_mut_ptr()) };
            let mut order = vec![0usize; n];
            for (o, &r) in rank.iter().enumerate() { order[r] = o; }
            let ends_r: Vec<[usize; 2]> = raw_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
            let lines = vec![y.to_line_row(0.09); m]; // tight AC lines (rate=0.30) so HVDC binds & bus 2 gen turns on
            let raw_buses = vec![
                [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
                [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
                [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            ];
            let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| raw_buses[o]).collect();
            let gens = vec![
                [rank[0] as f64, 0.0, 2.0, -1.0, 1.0, 0.02, 0.20, 0.50],
                [rank[2] as f64, 0.0, 2.0, -1.0, 1.0, 0.10, 3.00, 0.50],
            ];
            let ptr = unsafe {
                mp_create(t_len, 1.0, n, m, g, 0, ends_r.as_ptr(), buses_r.as_ptr(), lines.as_ptr(), gens.as_ptr(), std::ptr::null())
            };
            let dc_ends = [[rank[0], rank[2]]];
            let dc_params = [[-0.45, 0.45, -0.30, 0.30, -0.30, 0.30, 0.0, 0.0, f64::INFINITY, f64::INFINITY, 0.0, 0.0]];
            assert_eq!(unsafe { mp_set_hvdc(ptr, 1, dc_ends.as_ptr(), dc_params.as_ptr()) }, 0);

            let mut load = vec![[0.0; 2]; t_len * n];
            for t in 0..t_len {
                let raw_l = [[0.0, 0.0], [0.1, 0.02], [1.1 + 0.05 * t as f64, 0.20]];
                for r in 0..n { load[t * n + r] = raw_l[order[r]]; }
            }
            let mut bus = vec![[1.0, 0.0, -1.0, 0.0, 0.0, 0.0]; t_len * n];
            let mut gen = vec![[0.6, 0.1, 0.0, 0.0]; t_len * g];
            let mut thermal = vec![[0.0; 2]; t_len * m];
            let mut ang_lim = vec![[-1.0, 1.0, 0.0]; t_len * m];
            let mut nu_ramp = vec![0.0; (t_len - 1) * 2];
            let mut trace = vec![f64::NAN; 201];
            assert_eq!(unsafe { mp_solve_anchor(ptr, 0, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(), thermal.as_mut_ptr(), ang_lim.as_mut_ptr(), 1e-5, 80) }, 1);
            let iters = unsafe {
                mp_solve(ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(), thermal.as_mut_ptr(), ang_lim.as_mut_ptr(), std::ptr::null_mut(), nu_ramp.as_mut_ptr(), 200, 1e-6, 1e-9, 0.2, trace.as_mut_ptr(), 0)
            };
            assert!(iters >= 0 && trace[iters as usize] < 1e-9, "HVDC parallel failed: iters={iters}");
            let mut hv = vec![[0.0; 6]; t_len];
            assert_eq!(unsafe { mp_get_hvdc_state(ptr, hv.as_mut_ptr()) }, 0);
            for t in 0..t_len {
                assert!((hv[t][0] - 0.45).abs() < 1e-7, "expected HVDC binding at 0.45, got {}", hv[t][0]);
                let lp_fr = bus[t * n + rank[0]][2];
                let lp_to = bus[t * n + rank[2]][2];
                // Stationarity: (lp_to - lp_fr) + m_p = 0
                assert!((lp_to - lp_fr + hv[t][3]).abs() < 1e-8, "HVDC p stationarity mismatch");
                assert!(hv[t][3] > 0.1, "expected positive m_p at upper bound");
            }
            unsafe { mp_destroy(ptr) };
        }

        // --- Subtest B: Two DISCONNECTED AC islands coupled ONLY by HVDC ---
        {
            let (t_len, n, m, g) = (4usize, 4usize, 2usize, 2usize);
            let raw_ends = vec![[0usize, 1], [2, 3]]; // No AC link between {0,1} and {2,3}!
            let mut rank = vec![0usize; n];
            let all_edges = vec![[0usize, 1], [2, 3], [1, 2]];
            unsafe { mp_order(n, all_edges.len(), all_edges.as_ptr(), rank.as_mut_ptr()) };
            let mut order = vec![0usize; n];
            for (o, &r) in rank.iter().enumerate() { order[r] = o; }
            let ends_r: Vec<[usize; 2]> = raw_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
            let lines = vec![y.to_line_row(4.0); m];
            let raw_buses = vec![
                [0.0, 0.0, 0.95, 1.05, 0.0, 0.0], // island 1 angle ref
                [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
                [0.0, 0.0, 0.95, 1.05, 0.0, 0.0], // island 2 angle ref
                [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            ];
            let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| raw_buses[o]).collect();
            let gens = vec![
                [rank[0] as f64, 0.0, 2.0, -1.0, 1.0, 0.02, 0.25, 0.40],
                [rank[2] as f64, 0.0, 2.0, -1.0, 1.0, 0.05, 2.50, 0.40],
            ];
            let ptr = unsafe {
                mp_create(t_len, 1.0, n, m, g, 0, ends_r.as_ptr(), buses_r.as_ptr(), lines.as_ptr(), gens.as_ptr(), std::ptr::null())
            };
            let dc_ends = [[rank[1], rank[2]]];
            let dc_params = [[-0.60, 0.60, -0.30, 0.30, -0.30, 0.30, 0.0, 0.0, f64::INFINITY, f64::INFINITY, 0.0, 0.0]];
            assert_eq!(unsafe { mp_set_hvdc(ptr, 1, dc_ends.as_ptr(), dc_params.as_ptr()) }, 0);

            let mut load = vec![[0.0; 2]; t_len * n];
            for t in 0..t_len {
                let raw_l = [[0.0, 0.0], [0.1, 0.02], [0.0, 0.0], [0.8 + 0.1 * t as f64, 0.15]];
                for r in 0..n { load[t * n + r] = raw_l[order[r]]; }
            }
            let mut bus = vec![[1.0, 0.0, -1.0, 0.0, 0.0, 0.0]; t_len * n];
            let mut gen = vec![[0.5, 0.1, 0.0, 0.0]; t_len * g];
            let mut thermal = vec![[0.0; 2]; t_len * m];
            let mut ang_lim = vec![[-1.0, 1.0, 0.0]; t_len * m];
            let mut nu_ramp = vec![0.0; (t_len - 1) * 2];
            let mut trace = vec![f64::NAN; 201];
            let iters = unsafe {
                mp_solve(ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(), thermal.as_mut_ptr(), ang_lim.as_mut_ptr(), std::ptr::null_mut(), nu_ramp.as_mut_ptr(), 200, 1e-6, 1e-10, 0.2, trace.as_mut_ptr(), 0)
            };
            assert!(iters >= 0 && trace[iters as usize] < 1e-10, "Two-island HVDC failed: {iters}");
            let mut hv = vec![[0.0; 6]; t_len];
            assert_eq!(unsafe { mp_get_hvdc_state(ptr, hv.as_mut_ptr()) }, 0);
            for t in 0..t_len {
                assert!((hv[t][0] - 0.60).abs() < 1e-7, "expected island transfer 0.60, got {}", hv[t][0]);
            }
            unsafe { mp_destroy(ptr) };
        }

        // --- Subtest C: Lossy HVDC (loss0=0.01, loss1=0.05) AND Converter MVA Circle (s_max=0.40) ---
        for test_mva in [false, true] {
            let (t_len, n, m, g) = (3usize, 3usize, 3usize, 2usize);
            let raw_ends = vec![[0usize, 1], [1, 2], [0, 2]];
            let mut rank = vec![0usize; n];
            unsafe { mp_order(n, m, raw_ends.as_ptr(), rank.as_mut_ptr()) };
            let mut order = vec![0usize; n];
            for (o, &r) in rank.iter().enumerate() { order[r] = o; }
            let ends_r: Vec<[usize; 2]> = raw_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
            let lines = vec![y.to_line_row(0.25); m];
            let raw_buses = vec![
                [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
                [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
                [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            ];
            let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| raw_buses[o]).collect();
            let gens = vec![
                [rank[0] as f64, 0.0, 2.0, -0.5, 0.5, 0.02, 0.20, f64::INFINITY],
                [rank[2] as f64, 0.0, 2.0, -0.05, 0.05, 0.10, 3.00, f64::INFINITY],
            ];
            let ptr = unsafe {
                mp_create(t_len, 1.0, n, m, g, 0, ends_r.as_ptr(), buses_r.as_ptr(), lines.as_ptr(), gens.as_ptr(), std::ptr::null())
            };
            let dc_ends = [[rank[0], rank[2]]];
            let dc_params = if test_mva {
                [[-0.80, 0.80, -0.50, 0.50, -0.50, 0.50, 0.0, 0.0, 0.40, 0.40, 0.0, 0.0]]
            } else {
                [[-0.80, 0.80, -0.30, 0.30, -0.30, 0.30, 0.01, 0.05, f64::INFINITY, f64::INFINITY, 0.02, 0.01]]
            };
            assert_eq!(unsafe { mp_set_hvdc(ptr, 1, dc_ends.as_ptr(), dc_params.as_ptr()) }, 0);
            let mut load = vec![[0.0; 2]; t_len * n];
            for t in 0..t_len {
                let raw_l = [[0.0, 0.0], [0.1, 0.02], [1.1, 0.35]];
                for r in 0..n { load[t * n + r] = raw_l[order[r]]; }
            }
            let mut bus = vec![[1.0, 0.0, -1.0, 0.0, 0.0, 0.0]; t_len * n];
            let mut gen = vec![[0.5, 0.02, 0.0, 0.0]; t_len * g];
            let mut thermal = vec![[0.0; 2]; t_len * m];
            let mut ang_lim = vec![[-1.0, 1.0, 0.0]; t_len * m];
            let mut trace = vec![f64::NAN; 201];
            let iters = unsafe {
                mp_solve(ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(), thermal.as_mut_ptr(), ang_lim.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), 200, 1e-6, 1e-10, 0.2, trace.as_mut_ptr(), 0)
            };
            assert!(iters >= 0 && trace[iters as usize] < 1e-10, "HVDC test_mva={test_mva} failed: {iters}");
            let mut hv = vec![[0.0; 6]; t_len];
            assert_eq!(unsafe { mp_get_hvdc_state(ptr, hv.as_mut_ptr()) }, 0);
            for t in 0..t_len {
                if test_mva {
                    let s_fr = hv[t][0].hypot(hv[t][1]);
                    let s_to = hv[t][0].hypot(hv[t][2]);
                    assert!(s_fr <= 0.40 + 1e-7 && s_to <= 0.40 + 1e-7, "MVA circle violated: {s_fr}, {s_to}");
                    assert!(s_fr > 0.399 || s_to > 0.399, "expected MVA circle active: {s_fr}, {s_to}");
                } else {
                    assert!(hv[t][0] > 0.3, "expected positive lossy HVDC flow, got {}", hv[t][0]);
                    let lp_fr = bus[t * n + rank[0]][2];
                    let lp_to = bus[t * n + rank[2]][2];
                    let stat = (2.0 * 0.01 * hv[t][0] + 0.02 + 0.95 * lp_to - lp_fr + hv[t][3]).abs();
                    assert!(stat < 1e-8, "lossy HVDC stationarity mismatch: {stat:e}");
                }
            }
            unsafe { mp_destroy(ptr) };
        }
    }

    #[test]
    fn test_time_varying_dt_bounds_asymmetric_ramps_shunts_kkt() {
        let (t_len, n, m, g) = (4usize, 3usize, 3usize, 2usize);
        let raw_ends = vec![[0usize, 1], [1, 2], [0, 2]];
        let mut rank = vec![0usize; n];
        unsafe { mp_order(n, m, raw_ends.as_ptr(), rank.as_mut_ptr()) };
        let mut order = vec![0usize; n];
        for (o, &r) in rank.iter().enumerate() { order[r] = o; }
        let ends_r: Vec<[usize; 2]> = raw_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let y = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let lines = vec![y.to_line_row(3.0); m];
        let raw_buses = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| raw_buses[o]).collect();
        let gens = vec![
            [rank[0] as f64, 0.0, 2.0, -1.0, 1.0, 0.05, 0.40, f64::INFINITY],
            [rank[1] as f64, 0.0, 2.0, -1.0, 1.0, 0.10, 1.20, f64::INFINITY],
        ];
        let ptr = unsafe {
            mp_create(t_len, 1.0, n, m, g, 0, ends_r.as_ptr(), buses_r.as_ptr(), lines.as_ptr(), gens.as_ptr(), std::ptr::null())
        };
        assert_eq!(unsafe { mp_num_ramps(ptr) }, 0);

        let dt_t = [0.25, 0.5, 1.0, 2.0];
        assert_eq!(unsafe { mp_set_dt_periods(ptr, dt_t.as_ptr()) }, 0);

        // Gen 1 offline at t=1 (pmin=pmax=qmin=qmax=0), online at t=0,2,3
        let mut g_bounds = vec![[0.0; 6]; t_len * g];
        for t in 0..t_len {
            g_bounds[t * g + 0] = [0.0, 2.0, -1.0, 1.0, 0.05, 0.40 + 0.05 * t as f64];
            g_bounds[t * g + 1] = if t == 1 {
                [0.0, 0.0, 0.0, 0.0, 0.10, 1.20]
            } else {
                [0.0, 2.0, -1.0, 1.0, 0.10, 1.20]
            };
        }
        assert_eq!(unsafe { mp_set_gen_period_bounds(ptr, g_bounds.as_ptr()) }, 0);

        // Asymmetric ramps: gen 0 has one-sided [rd=+inf, ru=0.15] at t=0, [rd=0.10, ru=0.15] at t=1,2; gen 1 disabled
        let ramps = [
            [f64::INFINITY, 0.15], [f64::INFINITY, f64::INFINITY],
            [0.10, 0.15],          [f64::INFINITY, f64::INFINITY],
            [0.10, 0.15],          [f64::INFINITY, f64::INFINITY],
        ];
        assert_eq!(unsafe { mp_set_ramp_asymmetric(ptr, ramps.as_ptr()) }, 0);
        assert_eq!(unsafe { mp_num_ramps(ptr) }, 1);

        // Time-varying bus shunts (switched capacitor on bus 2)
        let mut shunts = vec![[0.0, 0.0]; t_len * n];
        for t in 0..t_len {
            shunts[t * n + rank[2]] = [0.0, 0.05 * (t as f64 + 1.0)];
        }
        assert_eq!(unsafe { mp_set_bus_period_shunts(ptr, shunts.as_ptr()) }, 0);

        let mults = [0.60, 0.70, 1.25, 0.65];
        let mut load = vec![[0.0; 2]; t_len * n];
        for t in 0..t_len {
            let raw_l = [[0.0, 0.0], [0.2 * mults[t], 0.05], [0.8 * mults[t], 0.20]];
            for r in 0..n { load[t * n + r] = raw_l[order[r]]; }
        }
        let mut bus = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; t_len * n];
        let mut gen = vec![[0.5, 0.05, 0.0, 0.0]; t_len * g];
        let mut thermal = vec![[0.0; 2]; t_len * m];
        let mut ang_lim = vec![[-1.0, 1.0, 0.0]; t_len * m];
        let mut nu_ramp = vec![0.0; (t_len - 1) * 1];
        let mut trace = vec![f64::NAN; 201];

        let ok = unsafe { mp_warmstart_decoupled(ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(), thermal.as_mut_ptr(), ang_lim.as_mut_ptr(), 1e-5, 80) };
        assert_eq!(ok, t_len as i32);

        let iters = unsafe {
            mp_solve(ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(), thermal.as_mut_ptr(), ang_lim.as_mut_ptr(), std::ptr::null_mut(), nu_ramp.as_mut_ptr(), 200, 1e-6, 1e-9, 0.2, trace.as_mut_ptr(), 0)
        };
        unsafe { mp_destroy(ptr) };
        assert!(iters >= 0 && trace[iters as usize] < 1e-9, "time-varying solve failed: {iters}");

        // Gen 1 must be strictly 0 at t=1
        assert!(gen[1 * g + 1][0].abs() < 1e-9 && gen[1 * g + 1][1].abs() < 1e-9, "offline gen1 non-zero: {:?}", gen[1 * g + 1]);
        // Asymmetric ramp checks on gen 0
        for t in 0..(t_len - 1) {
            let dp = gen[(t + 1) * g][0] - gen[t * g][0];
            let [rd, ru] = ramps[t * g];
            assert!(dp <= ru + 1e-8, "t={t} ramp-up violated: {dp} > {ru}");
            if rd.is_finite() {
                assert!(dp >= -rd - 1e-8, "t={t} ramp-down violated: {dp} < -{rd}");
            }
        }
    }

    #[test]
    fn test_energy_windows_hard_soft_and_overlapping_kkt() {
        let (t_len, n, m, g) = (6usize, 3usize, 3usize, 2usize);
        let raw_ends = vec![[0usize, 1], [1, 2], [0, 2]];
        let mut rank = vec![0usize; n];
        unsafe { mp_order(n, m, raw_ends.as_ptr(), rank.as_mut_ptr()) };
        let mut order = vec![0usize; n];
        for (o, &r) in rank.iter().enumerate() { order[r] = o; }
        let ends_r: Vec<[usize; 2]> = raw_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let y = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let lines = vec![y.to_line_row(3.0); m];
        let raw_buses = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| raw_buses[o]).collect();
        let gens = vec![
            [rank[0] as f64, 0.0, 2.0, -1.0, 1.0, 0.02, 0.30, 0.40], // cheap gen 0
            [rank[1] as f64, 0.0, 2.0, -1.0, 1.0, 0.05, 1.50, 0.40], // expensive gen 1
        ];
        let ptr = unsafe {
            mp_create(t_len, 1.0, n, m, g, 0, ends_r.as_ptr(), buses_r.as_ptr(), lines.as_ptr(), gens.as_ptr(), std::ptr::null())
        };
        let dt_t = [0.5, 1.0, 1.0, 0.5, 1.5, 1.0];
        assert_eq!(unsafe { mp_set_dt_periods(ptr, dt_t.as_ptr()) }, 0);

        // Window 0: gen 0 t=0..=3 hard UB e_max=1.6
        // Window 1: gen 0 t=2..=5 (overlaps!) hard LB e_min=2.0
        // Window 2: gen 1 t=0..=5 soft UB e_max=0.30 with c_e_ub=5.0
        let win_meta = [[0usize, 0, 3], [0, 2, 5], [1, 0, 5]];
        let win_spec = [
            [f64::NEG_INFINITY, 1.6, f64::INFINITY, f64::INFINITY],
            [2.0, f64::INFINITY, f64::INFINITY, f64::INFINITY],
            [f64::NEG_INFINITY, 0.30, f64::INFINITY, 5.0],
        ];
        assert_eq!(unsafe { mp_set_energy_windows(ptr, 3, win_meta.as_ptr(), win_spec.as_ptr()) }, 0);

        let mut load = vec![[0.0; 2]; t_len * n];
        for t in 0..t_len {
            let raw_l = [[0.0, 0.0], [0.20, 0.05], [0.75, 0.15]];
            for r in 0..n { load[t * n + r] = raw_l[order[r]]; }
        }
        let mut bus = vec![[1.0, 0.0, -1.0, 0.0, 0.0, 0.0]; t_len * n];
        let mut gen = vec![[0.5, 0.1, 0.0, 0.0]; t_len * g];
        let mut thermal = vec![[0.0; 2]; t_len * m];
        let mut ang_lim = vec![[-1.0, 1.0, 0.0]; t_len * m];
        let mut trace = vec![f64::NAN; 251];

        // Also exercises nullable nu_ramp when n_ramp > 0!
        let iters = unsafe {
            mp_solve(ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(), thermal.as_mut_ptr(), ang_lim.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), 250, 1e-6, 1e-10, 0.2, trace.as_mut_ptr(), 0)
        };
        assert!(iters >= 0 && trace[iters as usize] < 1e-10, "Energy windows solve failed: iters={iters}");

        let mut w_st = [[0.0; 4]; 3];
        assert_eq!(unsafe { mp_get_energy_window_state(ptr, w_st.as_mut_ptr()) }, 0);
        unsafe { mp_destroy(ptr) };

        // Verify actual energy integrals match dt_t * pg exactly
        for (wi, &[gi, t0, t1]) in win_meta.iter().enumerate() {
            let e_calc: f64 = (t0..=t1).map(|t| dt_t[t] * gen[t * g + gi][0]).sum();
            assert!((w_st[wi][0] - e_calc).abs() < 1e-10, "win {wi} energy mismatch");
        }
        // Window 0: hard UB e_max=1.6 must bind tightly
        assert!((w_st[0][0] - 1.6).abs() < 1e-7, "win 0 expected binding at 1.6, got {}", w_st[0][0]);
        assert!(w_st[0][2].abs() < 1e-10, "hard UB slack must be 0");
        assert!(w_st[0][3] > 0.1, "expected positive dual_lam on binding UB, got {}", w_st[0][3]);

        // Window 1: hard LB e_min=2.0 must be satisfied
        assert!(w_st[1][0] >= 2.0 - 1e-7, "win 1 LB violated: {}", w_st[1][0]);
        assert!(w_st[1][1].abs() < 1e-10, "hard LB slack must be 0");

        // Window 2: soft UB e_max=0.30 with c_e_ub=5.0 -> gen 1 forced > 0.30 by win 0 cap on gen 0!
        assert!(w_st[2][0] > 0.5, "expected gen 1 energy > 0.5, got {}", w_st[2][0]);
        assert!((w_st[2][2] - (w_st[2][0] - 0.30)).abs() < 1e-7, "soft UB slack mismatch");
        assert!((w_st[2][3] - 5.0).abs() < 1e-6, "expected soft UB dual == c_e_ub=5.0, got {}", w_st[2][3]);
    }

    #[test]
    fn test_combined_c3_features_tight_kkt_1e9() {
        // Exercises lazy rebuild across consecutive mp_set_* calls + simultaneous:
        // dt_t, gen_period_bounds (with offline period), asymmetric ramps, bus_period_shunts,
        // bus_pq_soft, thermal_soft, HVDC, BESS, and overlapping hard+soft energy windows to tol=1e-9.
        let (t_len, n, m, g, ns) = (6usize, 4usize, 4usize, 3usize, 1usize);
        let raw_ends = vec![[0usize, 1], [1, 2], [2, 3], [0, 3]];
        let mut rank = vec![0usize; n];
        unsafe { mp_order(n, m, raw_ends.as_ptr(), rank.as_mut_ptr()) };
        let mut order = vec![0usize; n];
        for (o, &r) in rank.iter().enumerate() { order[r] = o; }
        let ends_r: Vec<[usize; 2]> = raw_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let y = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let lines = vec![y.to_line_row(2.25); m];
        let raw_buses = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| raw_buses[o]).collect();
        let gens = vec![
            [rank[0] as f64, 0.0, 2.0, -1.0, 1.0, 0.03, 0.35, 0.30],
            [rank[1] as f64, 0.0, 2.0, -1.0, 1.0, 0.08, 0.95, 0.35],
            [rank[2] as f64, 0.0, 1.5, -0.8, 0.8, 0.12, 1.40, f64::INFINITY],
        ];
        let bess = vec![[rank[3] as f64, 0.25, 0.25, 0.10, 0.90, 0.50, 0.50, 0.95, 0.95, 1e-4, 1e-5]];

        let ptr = unsafe {
            mp_create(
                t_len, 1.0, n, m, g, ns,
                ends_r.as_ptr(), buses_r.as_ptr(), lines.as_ptr(), gens.as_ptr(), bess.as_ptr(),
            )
        };
        assert!(!ptr.is_null());

        let dt_t = [0.5, 1.0, 1.0, 0.75, 1.25, 0.5];
        assert_eq!(unsafe { mp_set_dt_periods(ptr, dt_t.as_ptr()) }, 0);

        let mut g_bounds = vec![[0.0; 6]; t_len * g];
        for t in 0..t_len {
            g_bounds[t * g + 0] = [0.0, 2.0, -1.0, 1.0, 0.03, 0.35 + 0.02 * t as f64];
            g_bounds[t * g + 1] = [0.0, 2.0, -1.0, 1.0, 0.08, 0.95];
            g_bounds[t * g + 2] = if t == 2 { [0.0, 0.0, 0.0, 0.0, 0.12, 1.40] } else { [0.0, 1.5, -0.8, 0.8, 0.12, 1.40] };
        }
        assert_eq!(unsafe { mp_set_gen_period_bounds(ptr, g_bounds.as_ptr()) }, 0);

        let mut ramps = vec![[f64::INFINITY, f64::INFINITY]; (t_len - 1) * g];
        for t in 0..(t_len - 1) {
            ramps[t * g + 0] = [0.22, 0.28];
            ramps[t * g + 1] = [0.30, 0.30];
        }
        assert_eq!(unsafe { mp_set_ramp_asymmetric(ptr, ramps.as_ptr()) }, 0);
        assert_eq!(unsafe { mp_num_ramps(ptr) }, 2);

        let mut shunts = vec![[0.0, 0.0]; t_len * n];
        for t in 0..t_len { shunts[t * n + rank[3]] = [0.0, 0.03 * (t as f64 + 1.0)]; }
        assert_eq!(unsafe { mp_set_bus_period_shunts(ptr, shunts.as_ptr()) }, 0);

        let pq_cfg = vec![[0.0, 40.0, 40.0, 0.0, 30.0, 30.0]; t_len * n];
        assert_eq!(unsafe { mp_set_bus_pq_soft(ptr, pq_cfg.as_ptr()) }, 0);
        let th_cfg = vec![[0.05, 20.0, 60.0]; t_len * m];
        assert_eq!(unsafe { mp_set_thermal_soft(ptr, th_cfg.as_ptr()) }, 0);

        let dc_ends = [[rank[0], rank[2]]];
        let dc_params = [[-0.40, 0.40, -0.25, 0.25, -0.25, 0.25, 0.0, 0.0, f64::INFINITY, f64::INFINITY, 0.01, 0.0]];
        assert_eq!(unsafe { mp_set_hvdc(ptr, 1, dc_ends.as_ptr(), dc_params.as_ptr()) }, 0);

        let win_meta = [[0usize, 0, 3], [0, 2, 5], [1, 0, 5]];
        let win_spec = [
            [f64::NEG_INFINITY, 2.2, f64::INFINITY, f64::INFINITY],
            [1.0, f64::INFINITY, f64::INFINITY, f64::INFINITY],
            [f64::NEG_INFINITY, 0.8, f64::INFINITY, 6.0],
        ];
        assert_eq!(unsafe { mp_set_energy_windows(ptr, 3, win_meta.as_ptr(), win_spec.as_ptr()) }, 0);

        let mults = [0.75, 1.05, 1.25, 1.15, 0.90, 0.80];
        let mut load = vec![[0.0; 2]; t_len * n];
        for t in 0..t_len {
            let raw_l = [[0.0, 0.0], [0.20 * mults[t], 0.05], [0.55 * mults[t], 0.12], [0.45 * mults[t], 0.10]];
            for r in 0..n { load[t * n + r] = raw_l[order[r]]; }
        }
        let mut bus = vec![[1.0, 0.0, -0.8, 0.0, 0.0, 0.0]; t_len * n];
        let mut gen = vec![[0.45, 0.05, 0.0, 0.0]; t_len * g];
        let mut thermal = vec![[0.0; 2]; t_len * m];
        let mut ang_lim = vec![[-1.0, 1.0, 0.0]; t_len * m];
        let mut bess_st = vec![[0.02, 0.02, 0.50, 0.0, 0.0, 0.0, 0.0]; t_len * ns];
        let mut nu_ramp = vec![0.0; (t_len - 1) * 2];
        let mut trace = vec![f64::NAN; 251];

        assert_eq!(
            unsafe { mp_warmstart_decoupled(ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(), thermal.as_mut_ptr(), ang_lim.as_mut_ptr(), 1e-5, 80) },
            t_len as i32
        );
        let iters = unsafe {
            mp_solve(
                ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(),
                thermal.as_mut_ptr(), ang_lim.as_mut_ptr(),
                bess_st.as_mut_ptr(), nu_ramp.as_mut_ptr(),
                250, 1e-6, 1e-9, 0.2, trace.as_mut_ptr(), 0,
            )
        };
        assert!(iters >= 0 && trace[iters as usize] < 1e-9, "Combined C3 solve failed: iters={iters}");

        let mut w_st = [[0.0; 4]; 3];
        assert_eq!(unsafe { mp_get_energy_window_state(ptr, w_st.as_mut_ptr()) }, 0);
        unsafe { mp_destroy(ptr) };

        assert!(gen[2 * g + 2][0].abs() < 1e-9, "offline gen 2 at t=2 must be 0");
        assert!(w_st[0][0] <= 2.2 + 1e-7 && w_st[1][0] >= 1.0 - 1e-7);
        for t in 0..(t_len - 1) {
            let dp0 = gen[(t + 1) * g][0] - gen[t * g][0];
            assert!(dp0 >= -0.22 - 1e-7 && dp0 <= 0.28 + 1e-7, "ramp0 violated at t={t}: {dp0}");
        }
    }

    #[test]
    fn test_degenerate_linear_cost_tight_ramp_tol_1e9() {
        // Regression test for tau_floor scaling + smooth reg damping:
        // Zero quadratic cost (c2 = 0), small normalized c1 (simulating high cost_scale),
        // tight asymmetric ramps across 12 periods must converge cleanly to tol = 1e-9.
        let (t_len, n, m, g) = (12usize, 5usize, 6usize, 4usize);
        let raw_ends = vec![[0usize, 1], [1, 2], [2, 3], [3, 4], [0, 4], [1, 3]];
        let mut rank = vec![0usize; n];
        unsafe { mp_order(n, m, raw_ends.as_ptr(), rank.as_mut_ptr()) };
        let mut order = vec![0usize; n];
        for (o, &r) in rank.iter().enumerate() { order[r] = o; }
        let ends_r: Vec<[usize; 2]> = raw_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let y = BranchAdmittance::from_pi_model(0.015, 0.08, 0.01, 1.0, 0.0);
        let lines = vec![y.to_line_row(2.0); m];
        let raw_buses = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| raw_buses[o]).collect();
        // Pure linear costs (c2 = 0.0) with high cost_scale-normalized c1 (~1e-4) + tight ramps
        let gens = vec![
            [rank[0] as f64, 0.0, 1.5, -0.8, 0.8, 0.0, 1.0e-4, 0.08],
            [rank[0] as f64, 0.0, 1.5, -0.8, 0.8, 0.0, 1.0e-4, 0.08], // twin identical linear gens (flat nullspace!)
            [rank[2] as f64, 0.0, 1.5, -0.8, 0.8, 0.0, 2.5e-4, 0.12],
            [rank[4] as f64, 0.0, 1.5, -0.8, 0.8, 0.0, 4.0e-4, 0.15],
        ];
        let ptr = unsafe {
            mp_create(t_len, 1.0, n, m, g, 0, ends_r.as_ptr(), buses_r.as_ptr(), lines.as_ptr(), gens.as_ptr(), std::ptr::null())
        };
        assert!(!ptr.is_null());

        let mut load = vec![[0.0; 2]; t_len * n];
        for t in 0..t_len {
            let phase = (t as f64) * std::f64::consts::PI / 6.0;
            let mult = 0.85 + 0.35 * phase.sin();
            let raw_l = [[0.0, 0.0], [0.25 * mult, 0.06], [0.35 * mult, 0.08], [0.45 * mult, 0.10], [0.30 * mult, 0.07]];
            for r in 0..n { load[t * n + r] = raw_l[order[r]]; }
        }
        let mut bus = vec![[1.0, 0.0, -2e-4, 0.0, 0.0, 0.0]; t_len * n];
        let mut gen = vec![[0.4, 0.05, 0.0, 0.0]; t_len * g];
        let mut thermal = vec![[0.0; 2]; t_len * m];
        let mut ang_lim = vec![[-1.0, 1.0, 0.0]; t_len * m];
        let mut nu_ramp = vec![0.0; (t_len - 1) * 4];
        let mut trace = vec![f64::NAN; 251];

        let iters = unsafe {
            mp_solve(
                ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(),
                thermal.as_mut_ptr(), ang_lim.as_mut_ptr(),
                std::ptr::null_mut(), nu_ramp.as_mut_ptr(),
                250, 1e-6, 1e-9, 0.2, trace.as_mut_ptr(), 0,
            )
        };
        unsafe { mp_destroy(ptr) };
        assert!(iters >= 0 && trace[iters as usize] < 1e-9, "Degenerate linear-cost tight-ramp failed: iters={iters}");
    }

    fn build_synthetic_meshed_grid(
        rows: usize,
        cols: usize,
        n_gen: usize,
        n_ramp: usize,
    ) -> (Vec<[usize; 2]>, Vec<[f64; 6]>, Vec<[f64; 9]>, Vec<[f64; 8]>) {
        let n = rows * cols;
        let mut raw_ends = Vec::with_capacity(n * 2 + n / 5);
        for r in 0..rows {
            for c in 0..cols {
                let u = r * cols + c;
                if c + 1 < cols { raw_ends.push([u, u + 1]); }
                if r + 1 < rows { raw_ends.push([u, u + cols]); }
                // Diagonal + longer chords every 5th node to mirror realistic transmission fill-in
                if r + 1 < rows && c + 1 < cols && ((r + c) % 5 == 0) {
                    raw_ends.push([u, (r + 1) * cols + (c + 1)]);
                }
                if r + 3 < rows && c + 2 < cols && (u % 17 == 0) {
                    raw_ends.push([u, (r + 3) * cols + (c + 2)]);
                }
            }
        }
        let m = raw_ends.len();
        let y = BranchAdmittance::from_pi_model(0.008, 0.045, 0.004, 1.0, 0.0);
        let lines = vec![y.to_line_row(16.0); m];
        let mut raw_buses = vec![[0.0, 0.0, 0.94, 1.06, f64::NEG_INFINITY, f64::INFINITY]; n];
        raw_buses[0][4] = 0.0;
        raw_buses[0][5] = 0.0;

        let stride = (n / n_gen).max(1);
        let mut raw_gens = Vec::with_capacity(n_gen);
        for gi in 0..n_gen {
            let b = (gi * stride) % n;
            let rlim = if gi < n_ramp { 0.45 } else { f64::INFINITY };
            let c2 = 0.04 + 0.01 * ((gi % 7) as f64);
            let c1 = 0.30 + 0.08 * ((gi % 11) as f64);
            raw_gens.push([b as f64, 0.0, 3.0, -1.5, 1.5, c2, c1, rlim]);
        }
        (raw_ends, raw_buses, lines, raw_gens)
    }

    #[test]
    fn test_hundreds_of_energy_windows_scaling() {
        // 256 overlapping hard + soft energy windows over T = 24 periods with 32 ramp-coupled gens.
        let t_len = 24usize;
        let (raw_ends, raw_buses, lines, raw_gens) = build_synthetic_meshed_grid(6, 5, 64, 32);
        let n = raw_buses.len();
        let m = raw_ends.len();
        let g = raw_gens.len();

        let mut rank = vec![0usize; n];
        unsafe { mp_order(n, m, raw_ends.as_ptr(), rank.as_mut_ptr()) };
        let mut order = vec![0usize; n];
        for (o, &r) in rank.iter().enumerate() { order[r] = o; }
        let ends_r: Vec<[usize; 2]> = raw_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| raw_buses[o]).collect();
        let gens_r: Vec<[f64; 8]> = raw_gens.iter().map(|r| {
            let mut o = *r; o[0] = rank[r[0] as usize] as f64; o
        }).collect();

        let ptr = unsafe {
            mp_create(t_len, 1.0, n, m, g, 0, ends_r.as_ptr(), buses_r.as_ptr(), lines.as_ptr(), gens_r.as_ptr(), std::ptr::null())
        };
        assert!(!ptr.is_null());

        // 256 overlapping energy windows (4 overlapping windows per generator across 64 gens)
        let mut win_meta = Vec::with_capacity(256);
        let mut win_spec = Vec::with_capacity(256);
        for gi in 0..g {
            win_meta.push([gi, 0, 11]);
            win_spec.push([f64::NEG_INFINITY, 10.0, f64::INFINITY, f64::INFINITY]); // hard UB
            win_meta.push([gi, 6, 17]);
            win_spec.push([0.1, 12.0, 20.0, f64::INFINITY]); // soft LB + hard UB
            win_meta.push([gi, 12, 23]);
            win_spec.push([f64::NEG_INFINITY, 9.0, f64::INFINITY, 15.0]); // soft UB
            win_meta.push([gi, 0, 23]);
            win_spec.push([0.2, 22.0, f64::INFINITY, f64::INFINITY]); // full-horizon hard
        }
        assert_eq!(unsafe { mp_set_energy_windows(ptr, win_meta.len(), win_meta.as_ptr(), win_spec.as_ptr()) }, 0);

        let mut load = vec![[0.0; 2]; t_len * n];
        for t in 0..t_len {
            let mult = 0.8 + 0.3 * ((t as f64) * std::f64::consts::PI / 12.0).sin();
            for r in 0..n {
                let orig = order[r];
                if orig > 0 { load[t * n + r] = [0.22 * mult, 0.04 * mult]; }
            }
        }
        let mut bus = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; t_len * n];
        let mut gen = vec![[0.35, 0.05, 0.0, 0.0]; t_len * g];
        let mut thermal = vec![[0.0; 2]; t_len * m];
        let mut ang_lim = vec![[-1.0, 1.0, 0.0]; t_len * m];
        let mut nu_ramp = vec![0.0; (t_len - 1) * 32];
        let mut trace = vec![f64::NAN; 151];

        let t0 = std::time::Instant::now();
        let iters = unsafe {
            mp_solve(
                ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(),
                thermal.as_mut_ptr(), ang_lim.as_mut_ptr(),
                std::ptr::null_mut(), nu_ramp.as_mut_ptr(),
                150, 1e-6, 1e-8, 0.2, trace.as_mut_ptr(), 0,
            )
        };
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut w_st = vec![[0.0; 4]; 256];
        assert_eq!(unsafe { mp_get_energy_window_state(ptr, w_st.as_mut_ptr()) }, 0);
        unsafe { mp_destroy(ptr) };

        assert!(iters >= 0 && trace[iters as usize] < 1e-8, "256 energy windows failed: iters={iters}");
        for (wi, &[gi, ts, te]) in win_meta.iter().enumerate() {
            let e_calc: f64 = (ts..=te).map(|t| gen[t * g + gi][0]).sum();
            assert!((w_st[wi][0] - e_calc).abs() < 1e-9, "win {wi} integral mismatch");
        }
        eprintln!(
            "  [256 energy windows x T=24, 32 ramps] iters={iters}, kkt={:.2e}, wall={ms:.1} ms",
            trace[iters as usize]
        );
    }

    #[test]
    fn test_utility_scale_6k_and_20k_x_48p_timing_and_ram() {
        // Synthetic utility-scale timing & RAM verification at:
        //  (A) 6,084 buses x 48 periods (full multi-period coupled AC-OPF solve + RAM audit)
        //  (B) 20,164 buses x 48 periods (full setup, RAM audit, and coupled multi-period solve)
        for &(rows, cols, n_gen, n_ramp, n_win, t_len, max_steps, tol) in &[
            (78usize, 78usize, 600usize, 32usize, 32usize, 48usize, 60usize, 1e-6_f64),
            (142usize, 142usize, 2000usize, 32usize, 32usize, 48usize, 40usize, 1e-6_f64),
        ] {
            let (raw_ends, raw_buses, lines, raw_gens) = build_synthetic_meshed_grid(rows, cols, n_gen, n_ramp);
            let n = raw_buses.len();
            let m = raw_ends.len();
            let g = raw_gens.len();

            let t_ord0 = std::time::Instant::now();
            let mut rank = vec![0usize; n];
            unsafe { mp_order(n, m, raw_ends.as_ptr(), rank.as_mut_ptr()) };
            let ord_ms = t_ord0.elapsed().as_secs_f64() * 1000.0;

            let mut order = vec![0usize; n];
            for (o, &r) in rank.iter().enumerate() { order[r] = o; }
            let ends_r: Vec<[usize; 2]> = raw_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
            let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| raw_buses[o]).collect();
            let gens_r: Vec<[f64; 8]> = raw_gens.iter().map(|r| {
                let mut o = *r; o[0] = rank[r[0] as usize] as f64; o
            }).collect();

            let t_cr0 = std::time::Instant::now();
            let ptr = unsafe {
                mp_create(t_len, 1.0, n, m, g, 0, ends_r.as_ptr(), buses_r.as_ptr(), lines.as_ptr(), gens_r.as_ptr(), std::ptr::null())
            };
            assert!(!ptr.is_null());

            let win_meta: Vec<[usize; 3]> = (0..n_win).map(|w| [w % g, (w * 3) % (t_len - 12), ((w * 3) % (t_len - 12)) + 11]).collect();
            let win_spec = vec![[0.0, 25.0, f64::INFINITY, f64::INFINITY]; n_win];
            assert_eq!(unsafe { mp_set_energy_windows(ptr, n_win, win_meta.as_ptr(), win_spec.as_ptr()) }, 0);
            unsafe { (*ptr).ensure_symbol_ready(); }
            let setup_ms = t_cr0.elapsed().as_secs_f64() * 1000.0;

            let (total_mb, scratch_mb, total_blocks, nc) = unsafe {
                let mref = &*ptr;
                (
                    mref.mem_bytes() as f64 / (1024.0 * 1024.0),
                    mref.scratch_mem_bytes() as f64 / (1024.0 * 1024.0),
                    mref.total_blocks(),
                    mref.n_coupled_buses(),
                )
            };
            // Strict memory budget check: must stay well under 12 GB even at 20k buses x 48 periods
            assert!(total_mb < 12_288.0, "RAM budget exceeded at {n}x{t_len}: {total_mb:.1} MB");

            let mut load = vec![[0.0; 2]; t_len * n];
            let p_load = (n_gen as f64) * 0.45 / (n as f64);
            let q_load = p_load * 0.15;
            for t in 0..t_len {
                let mult = 0.85 + 0.25 * ((t as f64) * std::f64::consts::PI / 24.0).sin();
                for r in 0..n {
                    if order[r] > 0 { load[t * n + r] = [p_load * mult, q_load * mult]; }
                }
            }
            let mut bus = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; t_len * n];
            let mut gen = vec![[0.45, 0.05, 0.0, 0.0]; t_len * g];
            let mut thermal = vec![[0.0; 2]; t_len * m];
            let mut ang_lim = vec![[-1.0, 1.0, 0.0]; t_len * m];
            let mut nu_ramp = vec![0.0; (t_len - 1) * n_ramp];
            let mut trace = vec![f64::NAN; max_steps + 1];

            let t_s0 = std::time::Instant::now();
            let iters = unsafe {
                mp_solve(
                    ptr, load.as_ptr(), bus.as_mut_ptr(), gen.as_mut_ptr(),
                    thermal.as_mut_ptr(), ang_lim.as_mut_ptr(),
                    std::ptr::null_mut(), nu_ramp.as_mut_ptr(),
                    max_steps, 1e-6, tol, 0.2, trace.as_mut_ptr(), 0,
                )
            };
            let solve_ms = t_s0.elapsed().as_secs_f64() * 1000.0;
            unsafe { mp_destroy(ptr) };

            assert!(iters >= 0 && trace[iters as usize] < tol, "{n}x{t_len} solve failed: iters={iters}");
            eprintln!(
                "  [SCALE {n}b x {t_len}p, m={m}, g={g}, ramp={n_ramp}, win={n_win}, nc={nc}, blocks={total_blocks}] \
                 order={ord_ms:.1}ms, setup={setup_ms:.1}ms, solve={solve_ms:.1}ms ({iters} iters, {:.1}ms/it, kkt={:.2e}), \
                 RAM={total_mb:.1} MB (shared_scratch={scratch_mb:.1} MB)",
                solve_ms / (iters.max(1) as f64),
                trace[iters as usize],
            );
        }
    }
}
