use super::*;
use native_grid_core::BranchAdmittance;

const SLACK: [f64; 6] = [0., 0., 1., 1., 0., 0.];
const LOAD: [f64; 6] = [0., 0., 0.9, 1.1, -3., 3.];

fn series(x: f64) -> [f64; 9] {
    BranchAdmittance::from_pi_model(0., x, 0., 1., 0.).to_line_row(4.)
}

#[test]
fn narrow_limits_use_the_signed_multiplier_and_auditor_box_width() {
    for dual in [-1., 1.] {
        let x = if dual > 0. { 1e-7 } else { 0. };
        assert!(fixed_box(x, 0., 1e-7, dual, 2e-7).unwrap());
    }
    assert!(fixed_box(0., 0., 5e-10, 0., 1e-8).unwrap());
    assert_eq!(
        at_bound(0., 0., 5e-10, 0., 1e-8),
        Err(SensitivityError::AmbiguousLimit)
    );
}

#[test]
fn flat_lossless_feeder_has_closed_form_load_responses() {
    // At zero flow, dQ/dV = 1/X and all real demand reaches the generator.
    let mut point = HardPoint {
        ends: &[[0, 1]],
        buses: &[SLACK, LOAD],
        lines: &[series(0.125)],
        angles: &[[-1., 1.]],
        generators: &[[0., -2., 2., -2., 2., 100., 250., 0.]],
        cost_scale: 500.,
        load: &[[0.; 2]; 2],
        bus: &[[1., 0., -0.5, 0., 0., 0.]; 2],
        dispatch: &[[0.; 4]],
        thermal: &[[0., 0.]],
        angle_dual: &[0.],
    };
    let s = point.sensitivities().unwrap();
    for bus in &s.nodal {
        assert!((bus.d_lmp_d_p.unwrap() - 200.).abs() < 1e-11);
    }
    assert_eq!(s.nodal[0].d_vm_d_q, Some(0.));
    assert!((s.nodal[1].d_vm_d_q.unwrap() + 0.125).abs() < 1e-14);
    assert_eq!(s.branches[0].second, Some(0.));
    assert_eq!(s.branches[0].d_cost_d_rate, Some(0.));
    assert!(s.ranked_openings().is_empty());
    point.angles = &[[-1., 0.]];
    assert_eq!(
        point.sensitivities().unwrap_err(),
        SensitivityError::AmbiguousLimit
    );
    point.load = &[[0., 0.], [0.1, 0.]];
    assert_eq!(
        point.sensitivities().unwrap_err(),
        SensitivityError::Unconverged
    );
}

#[test]
fn free_zero_cost_units_share_a_lossy_connection() {
    // Both terminal powers at the parent are fixed by demand. Either
    // generator can change its voltage while the other absorbs the change.
    let lines = [
        BranchAdmittance::from_pi_model(0.01, 0.1, 0., 1., 0.).to_line_row(4.),
        BranchAdmittance::from_pi_model(0.04, 0.2, 0., 1., 0.).to_line_row(4.),
    ];
    let point = HardPoint {
        ends: &[[0, 1], [2, 0]],
        buses: &[SLACK, LOAD, LOAD],
        lines: &lines,
        angles: &[[-1., 1.]; 2],
        generators: &[
            [1., -2., 2., -2., 2., 0., 0., 0.],
            [2., -2., 2., -2., 2., 0., 0., 0.],
        ],
        cost_scale: 1.,
        load: &[[0.; 2]; 3],
        bus: &[[1., 0., 0., 0., 0., 0.]; 3],
        dispatch: &[[0.; 4]; 2],
        thermal: &[[0.; 2]; 2],
        angle_dual: &[0.; 2],
    };
    let result = point.sensitivities().unwrap();
    assert_eq!(result.dimension, 4);
    assert_eq!(result.nodal[0].d_vm_d_q, Some(0.));
    for leaf in &result.nodal[1..] {
        assert_eq!(leaf.d_vm_d_q, None);
    }
    for node in &result.nodal {
        assert_eq!(node.d_lmp_d_p, Some(0.));
    }
    for line in &result.branches {
        assert_eq!(line.predicted_delta_cost(), Some(0.));
    }
}

#[test]
fn parallel_feeders_identify_only_the_compatible_load_responses() {
    // At fixed terminal magnitudes the single angle controls both P and Q.
    // Neither load at bus 1 can change alone. The free generator at bus 0
    // still has a well-defined real marginal cost slope.
    let lines = [
        BranchAdmittance::from_pi_model(0.01, 0.1, 0., 1., 0.).to_line_row(4.),
        BranchAdmittance::from_pi_model(0.03, 0.2, 0., 1., 0.).to_line_row(4.),
    ];
    let point = HardPoint {
        ends: &[[0, 1], [1, 0]],
        buses: &[SLACK, [0., 0., 1., 1., -3., 3.]],
        lines: &lines,
        angles: &[[-1., 1.]; 2],
        generators: &[[0., -2., 2., -2., 2., 1., 2., 0.]],
        cost_scale: 1.,
        load: &[[0.; 2]; 2],
        bus: &[[1., 0., -2., 0., 0., 0.]; 2],
        dispatch: &[[0.; 4]],
        thermal: &[[0.; 2]; 2],
        angle_dual: &[0.; 2],
    };
    let result = point.sensitivities().unwrap();
    assert_eq!(result.dimension, 3);
    assert!((result.nodal[0].d_lmp_d_p.unwrap() - 2.).abs() < 1e-12);
    assert_eq!(result.nodal[0].d_vm_d_q, Some(0.));
    assert_eq!(result.nodal[1].d_lmp_d_p, None);
    assert_eq!(result.nodal[1].d_vm_d_q, None);
    for line in result.branches {
        assert_eq!(line.predicted_delta_cost(), Some(0.));
    }
}

#[test]
fn common_rating_uses_both_terminal_multipliers() {
    // Both ends have the same |S| at fixed unit voltage. The common
    // rating has a unique slope even when the dual split is arbitrary.
    let a = 0.1_f64.asin();
    let q = 5. * (1. - a.cos());
    let rating = 0.5_f64.hypot(q);
    let mut line = series(0.2);
    line[8] = rating * rating;
    for share in [0.2, 0.7] {
        let point = HardPoint {
            ends: &[[0, 1]],
            buses: &[SLACK, [0., 0., 1., 1., -3., 3.]],
            lines: &[line],
            angles: &[[-1., 1.]],
            generators: &[
                [0., -2., 2., -2., 2., 1., 1., 0.],
                [1., -2., 2., -2., 2., 1., 4., 0.],
            ],
            cost_scale: 1.,
            load: &[[0.; 2]; 2],
            bus: &[[1., 0., -2., 0., 0., 0.], [1., -a, -3., 0., 0., 0.]],
            dispatch: &[[0.5, q, 0., 0.], [-0.5, q, 0., 0.]],
            thermal: &[[share * a.cos(), (1. - share) * a.cos()]],
            angle_dual: &[0.],
        };
        let s = point.sensitivities().unwrap();
        assert_eq!(s.active_thermal, 2);
        assert!((s.branches[0].d_cost_d_rate.unwrap() + 2. * rating * a.cos()).abs() < 1e-13);
    }
}

#[test]
fn binding_angle_sets_transfer_and_cost_curvature() {
    // P(z) = z/2. Generation costs are P^2 + P and P^2 + 4P.
    // The resulting value function is z^2/2 - 3z/2.
    let angle = 0.1_f64.asin();
    let q = 5. * (1. - angle.cos());
    let point = HardPoint {
        ends: &[[0, 1]],
        buses: &[SLACK, [0., 0., 1., 1., -3., 3.]],
        lines: &[series(0.2)],
        angles: &[[-1., angle]],
        generators: &[
            [0., -2., 2., -2., 2., 1., 1., 0.],
            [1., -2., 2., -2., 2., 1., 4., 0.],
        ],
        cost_scale: 1.,
        load: &[[0.; 2]; 2],
        bus: &[[1., 0., -2., 0., 0., 0.], [1., -angle, -3., 0., 0., 0.]],
        dispatch: &[[0.5, q, 0., 0.], [-0.5, q, 0., 0.]],
        thermal: &[[0., 0.]],
        angle_dual: &[5. * angle.cos()],
    };
    let result = point.sensitivities().unwrap();
    assert_eq!(result.active_angles, 1);
    let b = result.branches[0];
    assert!((b.first.unwrap() + 0.5).abs() < 1e-13);
    assert!((b.second.unwrap() - 1.).abs() < 1e-13);
    assert!((b.predicted_delta_cost().unwrap() - 1.).abs() < 1e-13);
    for node in result.nodal {
        assert!((node.d_lmp_d_p.unwrap() - 2.).abs() < 1e-13);
    }
}

#[test]
fn free_linear_unit_fixes_price_even_with_a_quadratic_unit_at_the_same_bus() {
    // At fixed voltages the leaf Q balance and the binding angle limit
    // determine the same local angle. The free linear unit fixes its price.
    let point = HardPoint {
        ends: &[[0, 1]],
        buses: &[SLACK, [0., 0., 1., 1., -3., 3.]],
        lines: &[series(0.2)],
        angles: &[[-1., 0.]],
        generators: &[
            [0., -2., 2., -2., 2., 1., 0.5, 0.],
            [1., -2., 2., 0., 0., 0., 1., 0.],
            [1., -2., 2., 0., 0., 1., 1., 0.],
        ],
        cost_scale: 1.,
        load: &[[0.; 2]; 2],
        bus: &[[1., 0., -0.5, 0., 0., 0.], [1., 0., -1., 0., 0., 0.]],
        dispatch: &[[0.; 4]; 3],
        thermal: &[[0., 0.]],
        angle_dual: &[2.5],
    };
    let s = point.sensitivities().unwrap();
    assert_eq!(s.nodal[1].d_lmp_d_p, Some(0.));
    assert_eq!(s.nodal[1].d_vm_d_q, None);
    assert_eq!(s.branches[0].second, None);
    assert!((s.nodal[0].d_lmp_d_p.unwrap() - 2.).abs() < 1e-14);
}

#[test]
fn identical_fixed_voltage_paths_share_one_reactive_equation() {
    let point = HardPoint {
        ends: &[[0, 2], [1, 2], [0, 3], [1, 3]],
        buses: &[
            SLACK,
            LOAD,
            [0., 0., 1., 1., -3., 3.],
            [0., 0., 1., 1., -3., 3.],
        ],
        lines: &[series(0.2); 4],
        angles: &[[-1., 1.]; 4],
        generators: &[
            [0., -2., 2., -2., 2., 1., 1., 0.],
            [1., -2., 2., -2., 2., 1., 1., 0.],
        ],
        cost_scale: 1.,
        load: &[[0.; 2]; 4],
        bus: &[[1., 0., -1., 0., 0., 0.]; 4],
        dispatch: &[[0.; 4]; 2],
        thermal: &[[0., 0.]; 4],
        angle_dual: &[0.; 4],
    };
    let s = point.sensitivities().unwrap();
    for bus in &s.nodal[..2] {
        assert!((bus.d_lmp_d_p.unwrap() - 1.).abs() < 1e-13);
    }
    assert!(s.nodal[2..].iter().all(|n| n.d_vm_d_q.is_none()));
    assert!(s
        .branches
        .iter()
        .all(|b| !b.is_bridge && b.second.is_none()));
    assert!(s.ranked_openings().is_empty());
}

#[test]
fn lossless_reactive_transfers_cross_an_intermediate_bus() {
    let point = HardPoint {
        ends: &[[0, 1], [1, 2]],
        buses: &[SLACK, LOAD, LOAD],
        lines: &[series(0.25), series(0.125)],
        angles: &[[-1., 1.]; 2],
        generators: &[
            [0., -2., 2., -2., 2., 2., 3., 0.],
            [2., 0., 0., -2., 2., 0., 0., 0.],
        ],
        cost_scale: 3.,
        load: &[[0.; 2]; 3],
        bus: &[[1., 0., -1., 0., 0., 0.]; 3],
        dispatch: &[[0.; 4]; 2],
        thermal: &[[0., 0.]; 2],
        angle_dual: &[0.; 2],
    };
    let result = point.sensitivities().unwrap();
    assert_eq!(result.nodal[0].d_vm_d_q, Some(0.));
    for bus in &result.nodal[1..] {
        assert!(bus.d_vm_d_q.is_none());
        assert!((bus.d_lmp_d_p.unwrap() - 4.).abs() < 1e-13);
    }
}

#[test]
fn reactive_sharing_preserves_prices_but_not_individual_voltages() {
    let point = HardPoint {
        ends: &[[0, 1], [2, 0]],
        buses: &[SLACK, LOAD, LOAD],
        lines: &[series(0.25), series(0.125)],
        angles: &[[-1., 1.]; 2],
        generators: &[
            [0., -2., 2., 0., 0., 2., 3., 0.],
            [1., 0., 0., -2., 2., 0., 0., 0.],
            [2., 0., 0., -2., 2., 0., 0., 0.],
        ],
        cost_scale: 3.,
        load: &[[0.; 2]; 3],
        bus: &[[1., 0., -1., 0., 0., 0.]; 3],
        dispatch: &[[0.; 4]; 3],
        thermal: &[[0., 0.]; 2],
        angle_dual: &[0.; 2],
    };
    let result = point.sensitivities().unwrap();
    assert_eq!(result.nodal[0].d_vm_d_q, Some(0.));
    for bus in &result.nodal[1..] {
        assert!(bus.d_vm_d_q.is_none());
        assert!((bus.d_lmp_d_p.unwrap() - 4.).abs() < 1e-13);
    }
    for edge in result.branches {
        assert_eq!(edge.second, Some(0.));
    }
}
