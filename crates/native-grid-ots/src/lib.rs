//! `native-grid-ots`: pure-Rust Tarjan bridge filter, O(|E|) exact AC KKT dual switching
//! sensitivity scorer, N-1 certified `SC-OTS` topology primitives, and discrete OLTC/PST/shunt helpers.

pub mod c3_multi_period;
#[cfg(feature = "native-hsl")]
pub mod curvature;
pub mod discrete;
pub mod scots;
pub mod sensitivity;

pub use c3_multi_period::{
    apply_c3_greedy_moves, assemble_multi_period_bus_shunts, c3_shunt_step_sensitivity,
    compute_multi_period_sensitivities, compute_multi_period_sensitivities_into,
    project_c3_shunts_from_q_mismatch, rank_multi_period_c3_moves,
    recompute_multi_period_admittance_c3, run_c3_coordinate_ascent,
    run_multi_period_c3_coordinate_ascent, select_c3_greedy_batch_steps, C3BatchStepProposal,
    C3CoordinateAscentConfig, C3CoordinateAscentReport, C3DiscreteControlConfig,
    C3PeriodControlState, C3PeriodEval, C3ShuntJumpReport, C3ShuntSpec, C3TransformerSpec,
    DiscreteControlKind, MultiPeriodMoveCandidate, MultiPeriodSensitivities, PeriodSlice,
};
pub use discrete::{
    compute_discrete_sensitivities, compute_discrete_sensitivities_ex, recompute_admittance_c3,
    recompute_branch_row, snap_oltc_tap, snap_pst_shift, snap_switched_shunt,
    DiscreteSensitivities, DiscreteSensitivitiesEx, OLTC_TAP_MAX, OLTC_TAP_MIN, OLTC_TAP_STEP,
    PST_SHIFT_MAX_DEG, PST_SHIFT_MIN_DEG, PST_SHIFT_STEP_DEG,
};
pub use native_grid_core::topology::{
    connected_components, connected_components_masked, find_bridges, is_connected_without,
    new_bridges_created,
};
pub use scots::{
    certify_scots_n1, check_scots_topology, list_non_bridge_contingencies, ScOtsN1Certification,
    ScOtsTopologyReport,
};
pub use sensitivity::{
    compute_first_order_sensitivity, rank_switch_candidates, FirstOrderSensitivity, SwitchCandidate,
};

#[cfg(test)]
mod tests {
    use super::*;
    use native_grid_core::{audit_ac_opf, BranchAdmittance, OpfOptions, OpfSolver};

    #[test]
    fn test_ots_first_order_sensitivity_matches_finite_difference_ac_opf() {
        // 3-bus ring with distinct impedances so switching sensitivity is non-trivial.
        let ends = vec![[0, 1], [1, 2], [0, 2]];
        let y0 = BranchAdmittance::from_pi_model(0.02, 0.08, 0.02, 1.02, 0.03);
        let y1 = BranchAdmittance::from_pi_model(0.03, 0.12, 0.02, 1.00, 0.0);
        let y2 = BranchAdmittance::from_pi_model(0.02, 0.15, 0.02, 0.98, -0.02);
        let lines = vec![
            y0.to_line_row(1.5 * 1.5),
            y1.to_line_row(1.5 * 1.5),
            y2.to_line_row(1.5 * 1.5),
        ];
        let buses = vec![
            [0.0, 0.05, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.02, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, -0.04, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let cs = 2000.0;
        let gens_raw = vec![
            [0.0, 0.0, 2.5, -1.5, 1.5, 100.0, 1000.0, 0.0],
            [1.0, 0.0, 2.5, -1.5, 1.5, 250.0, 2000.0, 0.0],
        ];
        let gens_sc: Vec<[f64; 7]> = gens_raw
            .iter()
            .map(|r| [r[0], r[1], r[2], r[3], r[4], r[5] / cs, r[6] / cs])
            .collect();
        let load = vec![[0.0, 0.0], [0.25, 0.05], [0.95, 0.20]];
        let bounds = vec![[-1.0, 1.0]; 3];

        let solve_cost = |l_in: &[[f64; 9]], b_in: &[[f64; 6]]| {
            let mut s = OpfSolver::new(&ends, b_in, l_in, &gens_sc).unwrap();
            let mut bus_io = vec![[1.0, 0.0, -0.3, 0.0, 0.0, 0.0]; 3];
            let mut gen_io = vec![[0.6, 0.1, 0.0, 0.0]; 2];
            let mut th_io = vec![[0.0; 2]; 3];
            let mut ang_io: Vec<[f64; 3]> = bounds.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
            let it = s
                .solve(&load, &mut bus_io, &mut gen_io, &mut th_io, Some(&mut ang_io), &OpfOptions { tol: 1e-9, ..Default::default() })
                .unwrap();
            assert!(it >= 0);
            let ang_d: Vec<f64> = ang_io.iter().map(|r| r[2]).collect();
            let rep = audit_ac_opf(
                &ends, b_in, l_in, &bounds, &gens_raw, cs, &load,
                &bus_io, &gen_io, &th_io, &ang_d, None, None, None, None, 1e-6,
            );
            assert!(rep.ok);
            (rep.cost, bus_io, th_io, ang_d)
        };

        let (base_cost, bus_io, th_io, ang_d) = solve_cost(&lines, &buses);
        let sens = compute_first_order_sensitivity(&ends, &lines, &bus_io, &th_io, &ang_d, cs);

        // Verify exact finite-difference parity: d(cost*)/dz_e == sens.g_adm[e]
        let eps = 1e-5;
        for e in 0..3 {
            let mut l_plus = lines.clone();
            let mut l_minus = lines.clone();
            for k in 0..8 {
                l_plus[e][k] *= 1.0 + eps;
                l_minus[e][k] *= 1.0 - eps;
            }
            let (cp, _, _, _) = solve_cost(&l_plus, &buses);
            let (cm, _, _, _) = solve_cost(&l_minus, &buses);
            let fd = (cp - cm) / (2.0 * eps);
            let rel = (fd - sens.g_adm[e]).abs() / fd.abs().max(1.0);
            assert!(rel < 1e-4, "edge {e}: fd={fd:.6} vs g_adm={:.6} (rel={rel:.2e})", sens.g_adm[e]);
        }

        // Verify exact Envelope Theorem discrete sensitivities (tap, shift, shunt)!
        let taps = [1.02, 1.00, 0.98];
        let dsens = compute_discrete_sensitivities(&ends, &lines, &taps, &bus_io, &th_io, cs);
        // Check tap sensitivity on branch 0
        let mut lp = lines.clone();
        let mut lm = lines.clone();
        lp[0] = recompute_branch_row(0.02, 0.08, 0.02, 1.02 + eps, 0.03, 1.5 * 1.5);
        lm[0] = recompute_branch_row(0.02, 0.08, 0.02, 1.02 - eps, 0.03, 1.5 * 1.5);
        let fd_tap = (solve_cost(&lp, &buses).0 - solve_cost(&lm, &buses).0) / (2.0 * eps);
        let rel_tap = (fd_tap - dsens.dj_dtap[0]).abs() / fd_tap.abs().max(1.0);
        assert!(rel_tap < 1e-4, "fd_tap={fd_tap:.6} vs dj_dtap={:.6}", dsens.dj_dtap[0]);

        // Check PST shift sensitivity on branch 0
        lp[0] = recompute_branch_row(0.02, 0.08, 0.02, 1.02, 0.03 + eps, 1.5 * 1.5);
        lm[0] = recompute_branch_row(0.02, 0.08, 0.02, 1.02, 0.03 - eps, 1.5 * 1.5);
        let fd_phi = (solve_cost(&lp, &buses).0 - solve_cost(&lm, &buses).0) / (2.0 * eps);
        let rel_phi = (fd_phi - dsens.dj_dphi[0]).abs() / fd_phi.abs().max(1.0);
        assert!(rel_phi < 1e-4, "fd_phi={fd_phi:.6} vs dj_dphi={:.6}", dsens.dj_dphi[0]);

        // Check shunt sensitivity on bus 2
        let mut bp = buses.clone();
        let mut bm = buses.clone();
        bp[2][1] += eps;
        bm[2][1] -= eps;
        let fd_bs = (solve_cost(&lines, &bp).0 - solve_cost(&lines, &bm).0) / (2.0 * eps);
        let rel_bs = (fd_bs - dsens.dj_dbs[2]).abs() / fd_bs.abs().max(1.0);
        assert!(rel_bs < 1e-4, "fd_bs={fd_bs:.6} vs dj_dbs={:.6}", dsens.dj_dbs[2]);

        let _ = base_cost;

        // Check discrete snapping helpers
        assert!((snap_oltc_tap(1.003, OLTC_TAP_MIN, OLTC_TAP_MAX, OLTC_TAP_STEP) - 1.0).abs() < 1e-12);
        assert!((snap_pst_shift(0.05, -0.48, 0.48, 0.04) - 0.04).abs() < 1e-12);
        assert_eq!(snap_switched_shunt(0.11, 0.05, 4), (2, 0.10));

        // Check SC-OTS topology report and full N-1 AC certification on K4
        let k4 = vec![[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]];
        let rep_k4 = check_scots_topology(4, &k4, &[0]);
        assert!(rep_k4.connected && rep_k4.two_edge_preserved && rep_k4.new_bridges.is_empty());
        let cands = rank_switch_candidates(3, &ends, &sens, false, 3);
        assert_eq!(cands.len(), 3);

        // Certify K4 with edge 0 opened using native-grid-scopf Batched SIMD N-1!
        let y_k4 = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
        let lines_k4 = vec![y_k4.to_line_row(2.0 * 2.0); 6];
        let bounds_k4 = vec![[-1.0, 1.0]; 6];
        let buses_k4 = vec![
            [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let gens_k4 = vec![
            [0.0, 0.0, 3.0, -1.5, 1.5, 0.05, 0.50],
            [2.0, 0.0, 3.0, -1.5, 1.5, 0.10, 0.90],
        ];
        let load_k4 = vec![[0.0, 0.0], [0.4, 0.1], [0.3, 0.05], [0.5, 0.1]];
        let lt_k4 = vec![0.0; 6];
        let sh_k4 = vec![0.0; 6];
        let cert = certify_scots_n1(
            &k4, &buses_k4, &lines_k4, &bounds_k4, &gens_k4, &load_k4, &lt_k4, &sh_k4,
            0, &[0], 2, native_grid_scopf::BatchMode::Auto,
        );
        assert!(cert.topology_ok && cert.base_converged);
        assert_eq!(cert.n_contingencies, 5);
        assert_eq!(cert.n_converged, 5);
        assert!(cert.max_kkt < 1e-5);
    }

    #[test]
    fn test_discrete_sensitivities_ex_dj_dgs_finite_difference_parity() {
        // 3-bus ring with asymmetric C3 branch admittances and non-zero bus shunts (gs, bs).
        let ends = vec![[0, 1], [1, 2], [0, 2]];
        let lines = vec![
            recompute_admittance_c3(
                2.9411764705882355, -11.764705882352942, 0.02,
                0.008, -0.015, 0.005, -0.012,
                1.02, 0.03, 1.5 * 1.5,
            ),
            recompute_admittance_c3(
                1.9607843137254901, -7.8431372549019605, 0.02,
                0.003, -0.007, 0.004, -0.009,
                1.00, 0.0, 1.5 * 1.5,
            ),
            recompute_admittance_c3(
                0.8733624454148472, -6.550218340611354, 0.02,
                0.002, -0.006, 0.001, -0.004,
                0.98, -0.02, 1.5 * 1.5,
            ),
        ];
        let taps = [1.02, 1.00, 0.98];
        let buses = vec![
            [0.01, 0.05, 0.95, 1.05, 0.0, 0.0],
            [0.02, 0.02, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            [0.03, -0.04, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
        ];
        let cs = 2000.0;
        let gens_raw = vec![
            [0.0, 0.0, 2.5, -1.5, 1.5, 100.0, 1000.0, 0.0],
            [1.0, 0.0, 2.5, -1.5, 1.5, 250.0, 2000.0, 0.0],
        ];
        let gens_sc: Vec<[f64; 7]> = gens_raw
            .iter()
            .map(|r| [r[0], r[1], r[2], r[3], r[4], r[5] / cs, r[6] / cs])
            .collect();
        let load = vec![[0.0, 0.0], [0.25, 0.05], [0.95, 0.20]];
        let bounds = vec![[-1.0, 1.0]; 3];

        let solve_cost = |l_in: &[[f64; 9]], b_in: &[[f64; 6]]| {
            let mut s = OpfSolver::new(&ends, b_in, l_in, &gens_sc).unwrap();
            let mut bus_io = vec![[1.0, 0.0, -0.3, 0.0, 0.0, 0.0]; 3];
            let mut gen_io = vec![[0.6, 0.1, 0.0, 0.0]; 2];
            let mut th_io = vec![[0.0; 2]; 3];
            let mut ang_io: Vec<[f64; 3]> = bounds.iter().map(|&[lo, hi]| [lo, hi, 0.0]).collect();
            let it = s
                .solve(
                    &load,
                    &mut bus_io,
                    &mut gen_io,
                    &mut th_io,
                    Some(&mut ang_io),
                    &OpfOptions {
                        tol: 1e-11,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert!(it >= 0, "solver did not converge: it={it}");
            let ang_d: Vec<f64> = ang_io.iter().map(|r| r[2]).collect();
            let rep = audit_ac_opf(
                &ends, b_in, l_in, &bounds, &gens_raw, cs, &load, &bus_io, &gen_io, &th_io,
                &ang_d, None, None, None, None, 1e-9,
            );
            assert!(rep.ok, "audit failed: kkt={:.3e}", rep.kkt);
            (rep.cost, bus_io, th_io)
        };

        let (_, bus_io, th_io) = solve_cost(&lines, &buses);
        let dsens = compute_discrete_sensitivities(&ends, &lines, &taps, &bus_io, &th_io, cs);
        let dsens_ex = compute_discrete_sensitivities_ex(&ends, &lines, &taps, &bus_io, &th_io, cs);

        // Bit-identical backward compatibility with compute_discrete_sensitivities.
        assert_eq!(dsens_ex.dj_dtap, dsens.dj_dtap);
        assert_eq!(dsens_ex.dj_dphi, dsens.dj_dphi);
        assert_eq!(dsens_ex.dj_dbs, dsens.dj_dbs);
        assert_eq!(dsens_ex.dj_dgs.len(), buses.len());

        // Verify exact finite-difference parity (< 1e-9 relative error) for dj_dgs on every bus.
        // Richardson-extrapolated central difference cancels O(eps^2) curvature error cleanly.
        let eps1 = 4e-4;
        let eps2 = 2e-4;
        for b in 0..buses.len() {
            let fd = |h: f64| {
                let mut bp = buses.clone();
                let mut bm = buses.clone();
                bp[b][0] += h;
                bm[b][0] -= h;
                (solve_cost(&lines, &bp).0 - solve_cost(&lines, &bm).0) / (2.0 * h)
            };
            let d1 = fd(eps1);
            let d2 = fd(eps2);
            let richardson = (4.0 * d2 - d1) / 3.0;
            let rel = (richardson - dsens_ex.dj_dgs[b]).abs() / richardson.abs().max(1.0);
            assert!(
                rel < 1e-9,
                "bus {b}: fd_gs={richardson:.12} vs dj_dgs={:.12} (rel={rel:.3e})",
                dsens_ex.dj_dgs[b]
            );
            // Positive shunt conductance increases active power consumption -> positive dJ/dg_s.
            assert!(dsens_ex.dj_dgs[b] > 0.0);
        }

        // Also verify asymmetric C3 branch tap/shift sensitivities match FD (< 1e-9).
        let fd_tap = |h: f64| {
            let mut lp = lines.clone();
            let mut lm = lines.clone();
            lp[0] = recompute_admittance_c3(
                2.9411764705882355, -11.764705882352942, 0.02,
                0.008, -0.015, 0.005, -0.012,
                1.02 + h, 0.03, 1.5 * 1.5,
            );
            lm[0] = recompute_admittance_c3(
                2.9411764705882355, -11.764705882352942, 0.02,
                0.008, -0.015, 0.005, -0.012,
                1.02 - h, 0.03, 1.5 * 1.5,
            );
            (solve_cost(&lp, &buses).0 - solve_cost(&lm, &buses).0) / (2.0 * h)
        };
        let rich_tap = (4.0 * fd_tap(eps2) - fd_tap(eps1)) / 3.0;
        let rel_tap = (rich_tap - dsens_ex.dj_dtap[0]).abs() / rich_tap.abs().max(1.0);
        assert!(
            rel_tap < 1e-9,
            "asymmetric C3 tap: fd={rich_tap:.12} vs dj_dtap={:.12} (rel={rel_tap:.3e})",
            dsens_ex.dj_dtap[0]
        );

        let fd_phi = |h: f64| {
            let mut lp = lines.clone();
            let mut lm = lines.clone();
            lp[0] = recompute_admittance_c3(
                2.9411764705882355, -11.764705882352942, 0.02,
                0.008, -0.015, 0.005, -0.012,
                1.02, 0.03 + h, 1.5 * 1.5,
            );
            lm[0] = recompute_admittance_c3(
                2.9411764705882355, -11.764705882352942, 0.02,
                0.008, -0.015, 0.005, -0.012,
                1.02, 0.03 - h, 1.5 * 1.5,
            );
            (solve_cost(&lp, &buses).0 - solve_cost(&lm, &buses).0) / (2.0 * h)
        };
        let rich_phi = (4.0 * fd_phi(eps2) - fd_phi(eps1)) / 3.0;
        let rel_phi = (rich_phi - dsens_ex.dj_dphi[0]).abs() / rich_phi.abs().max(1.0);
        assert!(
            rel_phi < 1e-9,
            "asymmetric C3 phi: fd={rich_phi:.12} vs dj_dphi={:.12} (rel={rel_phi:.3e})",
            dsens_ex.dj_dphi[0]
        );
    }

    #[test]
    fn test_recompute_admittance_c3_exact_parity() {
        // 1. Symmetric pi model parity with recompute_branch_row.
        let (r, x, b_ch, tap, shift_rad, rate_sq) = (0.017, 0.092, 0.034, 1.0375, -0.115, 6.25);
        let denom = r * r + x * x;
        let g_sr = r / denom;
        let b_sr = -x / denom;
        let sym_std = recompute_branch_row(r, x, b_ch, tap, shift_rad, rate_sq);
        let sym_c3 = recompute_admittance_c3(
            g_sr, b_sr, b_ch, 0.0, 0.0, 0.0, 0.0, tap, shift_rad, rate_sq,
        );
        for k in 0..9 {
            assert!(
                (sym_std[k] - sym_c3[k]).abs() <= 1e-15,
                "symmetric entry {k}: std={} vs c3={}",
                sym_std[k],
                sym_c3[k]
            );
        }

        // 2. Asymmetric C3 transformer exact flow parity against c3_spec.py:2284-2373.
        struct C3Case {
            g_sr: f64,
            b_sr: f64,
            b_ch: f64,
            g_fr: f64,
            b_fr: f64,
            g_to: f64,
            b_to: f64,
            tap: f64,
            shift_rad: f64,
            rate_sq: f64,
            vf: f64,
            af: f64,
            vt: f64,
            at: f64,
        }
        let cases = [
            C3Case {
                g_sr: 2.35, b_sr: -14.72, b_ch: 0.041,
                g_fr: 0.012, b_fr: -0.029, g_to: 0.007, b_to: 0.019,
                tap: 1.045, shift_rad: 0.173, rate_sq: 9.0,
                vf: 1.03, af: 0.21, vt: 0.98, at: -0.09,
            },
            C3Case {
                g_sr: 0.42, b_sr: -9.85, b_ch: 0.018,
                g_fr: 0.005, b_fr: 0.011, g_to: 0.014, b_to: -0.031,
                tap: 0.9625, shift_rad: -0.244, rate_sq: f64::INFINITY,
                vf: 0.97, af: -0.35, vt: 1.04, at: 0.14,
            },
            C3Case {
                g_sr: 1.10, b_sr: -8.30, b_ch: 0.025,
                g_fr: 0.003, b_fr: -0.004, g_to: 0.009, b_to: 0.006,
                tap: 1.0, shift_rad: 0.0, rate_sq: 4.0,
                vf: 1.01, af: 0.08, vt: 0.99, at: -0.05,
            },
        ];

        for c in &cases {
            let row = recompute_admittance_c3(
                c.g_sr, c.b_sr, c.b_ch, c.g_fr, c.b_fr, c.g_to, c.b_to, c.tap, c.shift_rad, c.rate_sq,
            );
            let [gff, bff, gft, bft, gtt, btt, gtf, btf, rsq] = row;
            if c.rate_sq.is_finite() {
                assert_eq!(rsq, c.rate_sq);
            } else {
                assert!(rsq.is_infinite() && rsq.is_sign_positive());
            }

            // Native-grid polar flow equations using [gff, bff, gft, bft, gtt, btt, gtf, btf].
            let dva = c.af - c.at;
            let (sd, cd) = dva.sin_cos();
            let vft = c.vf * c.vt;
            let pf_ng = gff * c.vf * c.vf + vft * (gft * cd + bft * sd);
            let qf_ng = -bff * c.vf * c.vf + vft * (gft * sd - bft * cd);
            let pt_ng = gtt * c.vt * c.vt + vft * (gtf * cd - btf * sd);
            let qt_ng = -btt * c.vt * c.vt + vft * (-gtf * sd - btf * cd);

            // Reference C3 flow equations directly from c3_spec.py:2317-2342.
            let dth = c.af - c.at - c.shift_rad;
            let vf2_t2 = (c.vf / c.tap) * (c.vf / c.tap);
            let vt2 = c.vt * c.vt;
            let vv_t = (c.vf * c.vt) / c.tap;
            let vv_cos = vv_t * dth.cos();
            let vv_sin = vv_t * dth.sin();
            let pf_c3 = (c.g_sr + c.g_fr) * vf2_t2 - c.g_sr * vv_cos - c.b_sr * vv_sin;
            let qf_c3 = -(c.b_sr + c.b_fr + 0.5 * c.b_ch) * vf2_t2 + c.b_sr * vv_cos - c.g_sr * vv_sin;
            let pt_c3 = (c.g_sr + c.g_to) * vt2 - c.g_sr * vv_cos + c.b_sr * vv_sin;
            let qt_c3 = -(c.b_sr + c.b_to + 0.5 * c.b_ch) * vt2 + c.b_sr * vv_cos + c.g_sr * vv_sin;

            assert!((pf_ng - pf_c3).abs() < 1e-14, "p_fr mismatch: ng={pf_ng} vs c3={pf_c3}");
            assert!((qf_ng - qf_c3).abs() < 1e-14, "q_fr mismatch: ng={qf_ng} vs c3={qf_c3}");
            assert!((pt_ng - pt_c3).abs() < 1e-14, "p_to mismatch: ng={pt_ng} vs c3={pt_c3}");
            assert!((qt_ng - qt_c3).abs() < 1e-14, "q_to mismatch: ng={qt_ng} vs c3={qt_c3}");
        }

        // 3. Guard tap <= 0.0 falls back to tap = 1.0 (matching AC line / default tap convention).
        let row_zero_tap = recompute_admittance_c3(
            1.5, -10.0, 0.02, 0.01, -0.02, 0.03, 0.04, 0.0, 0.0, 5.0,
        );
        let row_unit_tap = recompute_admittance_c3(
            1.5, -10.0, 0.02, 0.01, -0.02, 0.03, 0.04, 1.0, 0.0, 5.0,
        );
        assert_eq!(row_zero_tap, row_unit_tap);
    }
}
