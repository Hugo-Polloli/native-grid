#![cfg(feature = "native-lu")]

use native_grid_pf::{
    Branch, Bus, BusType, Complex as C, Error, Network, Options, PowerFlow, Source,
};

fn line(from: usize, to: usize) -> Branch {
    Branch {
        from,
        to,
        r: 0.02,
        x: 0.1,
        charging: 0.,
        tap: 1.,
        shift: 0.,
    }
}
fn bus(kind: BusType) -> Bus {
    Bus {
        kind,
        p: 0.,
        q: 0.,
        vm: 1.,
        q_min: f64::NEG_INFINITY,
        q_max: f64::INFINITY,
    }
}
fn polar(vm: f64, angle: f64) -> C {
    C::new(angle.cos() * vm, angle.sin() * vm)
}
fn close(a: C, b: C) {
    assert!((a - b).norm() < 1e-10, "{a:?} vs {b:?}");
}

#[test]
fn tapped_phase_shifter_and_charging_in_both_orientations() {
    let line = Branch {
        tap: 1.04,
        shift: 0.13,
        charging: 0.03,
        ..line(0, 1)
    };
    let shunt = [C::new(0.01, -0.05), C::new(0.04, 0.07)];
    let grid = Network::new(shunt.to_vec(), vec![line]).unwrap();
    let v = [polar(1.05, 0.4), polar(0.98, 0.2)];
    let a = polar(line.tap, line.shift);
    let series = (v[0] / a - v[1]) / C::new(line.r, line.x);
    let charge = C::new(0., line.charging * 0.5);
    let i0 = shunt[0] * v[0] + (series + charge * v[0] / a) / a.conj();
    let i1 = (shunt[1] + charge) * v[1] - series;
    let s = [v[0] * i0.conj(), v[1] * i1.conj()];
    let schedule = [
        Bus {
            p: s[0].re,
            vm: 1.05,
            ..bus(BusType::Slack)
        },
        Bus {
            p: s[1].re,
            q: s[1].im,
            ..bus(BusType::Pq)
        },
    ];
    let mut solver = PowerFlow::new(&grid);
    let sol = solver
        .solve(&schedule, None, None, Options::default())
        .unwrap();
    for i in 0..2 {
        close(sol.injection[i], s[i]);
        close(sol.voltage[i], v[i] * polar(1., -0.4));
    }
    let warm = solver
        .solve(&schedule, Some(&v), None, Options::default())
        .unwrap();
    assert_eq!(warm.iterations, 0);
    close(warm.voltage[0], v[0]);
    close(warm.voltage[1], v[1]);
}

#[test]
fn lower_upper_and_fixed_reactive_limits_obey_the_voltage_direction() {
    let grid = Network::new(vec![C::ZERO; 2], vec![line(0, 1)]).unwrap();
    let mut solver = PowerFlow::new(&grid);
    let limits = Options {
        reactive_limits: true,
        ..Options::default()
    };
    for (vm, q_min, q_max, side, target) in [
        (1.08, -1., 0.2, 1, 0.2),
        (0.92, -0.2, 1., -1, -0.2),
        (1.05, 0., 0., 1, 0.),
    ] {
        let control = [
            bus(BusType::Slack),
            Bus {
                vm,
                q_min,
                q_max,
                ..bus(BusType::Pv)
            },
        ];
        let free = solver
            .solve(&control, None, None, Options::default())
            .unwrap();
        assert!((free.voltage[1].norm() - vm).abs() < 1e-12);
        let limited = solver.solve(&control, None, None, limits).unwrap();
        assert_eq!(limited.limited, [0, side]);
        close(limited.injection[1], C::new(0., target));
        assert!(f64::from(side) * (limited.voltage[1].norm() - vm) < 0.);
    }
}

#[test]
fn screening_can_release_intact_limits_in_both_directions() {
    let branch = Branch {
        r: 0.,
        ..line(0, 1)
    };
    let grid = Network::new(vec![C::ZERO; 2], vec![branch; 2]).unwrap();
    let opts = Options {
        reactive_limits: true,
        ..Options::default()
    };
    // At P = 0 the two parallel lines require Q = 20 V (V - 1).
    // Opening one halves that requirement at the voltage target.
    for (vm, lo, hi, side) in [(1.05, -1., 0.8, 1), (0.95, -0.7, 1., -1)] {
        let schedule = [
            bus(BusType::Slack),
            Bus {
                vm,
                q_min: lo,
                q_max: hi,
                ..bus(BusType::Pv)
            },
        ];
        let mut solver = PowerFlow::new(&grid);
        let base = solver.solve(&schedule, None, None, opts).unwrap();
        assert_eq!(base.limited[1], side);
        let cuts = [0, 1, 0];
        let serial = grid.screen(&schedule, &base.voltage, &cuts, opts, 1);
        let parallel = grid.screen(&schedule, &base.voltage, &cuts, opts, 2);
        for (one, two) in serial.into_iter().zip(parallel) {
            let one = one.unwrap();
            assert_eq!(one.limited[1], 0);
            close(one.voltage[1], C::new(vm, 0.));
            close(one.injection[1], C::new(0., 10. * vm * (vm - 1.)));
            assert_eq!(one.voltage, two.unwrap().voltage);
        }
    }
}

#[test]
fn outage_can_activate_a_previously_free_voltage_controller() {
    let circuit = Branch {
        r: 0.,
        ..line(0, 1)
    };
    let grid = Network::new(vec![C::ZERO; 2], vec![circuit; 2]).unwrap();
    let opts = Options {
        reactive_limits: true,
        ..Options::default()
    };
    // At P = 0 the intact injections are 1.05 and -0.95 respectively.
    // Removing one circuit halves the Q required at the voltage target.
    for (vm, lo, hi, side, q) in [(1.05, 0.8, 2., -1, 0.8), (0.95, -2., -0.7, 1, -0.7)] {
        let input = [
            bus(BusType::Slack),
            Bus {
                vm,
                q_min: lo,
                q_max: hi,
                ..bus(BusType::Pv)
            },
        ];
        let base = PowerFlow::new(&grid)
            .solve(&input, None, None, opts)
            .unwrap();
        assert_eq!(base.limited[1], 0);
        for result in grid.screen(&input, &base.voltage, &[1, 0, 1], opts, 1) {
            let solved = result.unwrap();
            assert_eq!(solved.limited[1], side);
            close(
                solved.voltage[1],
                C::new(0.5 + (0.25_f64 + q / 10.).sqrt(), 0.),
            );
            close(solved.injection[1], C::new(0., q));
        }
    }
}

#[test]
fn changed_pivot_does_not_affect_later_outages() {
    // Opening the inductive line leaves a resistor. At a flat start
    // the two diagonal Jacobian entries vanish, but the system is invertible.
    let lines = vec![
        Branch {
            r: 0.,
            ..line(0, 1)
        },
        Branch {
            r: 1.,
            x: 0.,
            ..line(0, 1)
        },
    ];
    let grid = Network::new(vec![C::ZERO; 2], lines).unwrap();
    let input = [
        bus(BusType::Slack),
        Bus {
            p: -0.1,
            ..bus(BusType::Pq)
        },
    ];
    let opts = Options::default();
    let base = [C::ONE; 2];
    let cuts = [1, 0, 1, 0];
    let serial = grid.screen(&input, &base, &cuts, opts, 1);
    let parallel = grid.screen(&input, &base, &cuts, opts, 4);
    for ((k, a), b) in cuts.into_iter().zip(serial).zip(parallel) {
        let x = a.unwrap();
        assert_eq!(x.voltage, b.unwrap().voltage);
        close(x.injection[1], C::new(-0.1, 0.));
        if k == 0 {
            close(x.voltage[1], C::new(0.5 + 0.15_f64.sqrt(), 0.));
        }
    }
}

#[test]
fn adjacent_controllers_can_release_a_previously_violated_limit() {
    let circuit = |from, to| Branch {
        r: 0.01,
        x: 0.05,
        ..line(from, to)
    };
    let grid = Network::new(
        vec![C::ZERO; 4],
        vec![
            circuit(0, 1),
            Branch {
                r: 0.005,
                x: 0.02,
                ..line(1, 2)
            },
            circuit(2, 3),
            circuit(3, 0),
        ],
    )
    .unwrap();
    let schedule = [
        Bus {
            p: 0.4,
            ..bus(BusType::Slack)
        },
        Bus {
            p: 0.1,
            vm: 1.05,
            q_min: -0.25,
            q_max: 0.05,
            ..bus(BusType::Pv)
        },
        Bus {
            p: 0.1,
            vm: 0.98,
            q_min: -0.6,
            q_max: 0.4,
            ..bus(BusType::Pv)
        },
        Bus {
            p: -0.6,
            q: -0.3,
            ..bus(BusType::Pq)
        },
    ];
    let mut solver = PowerFlow::new(&grid);
    let base = solver
        .solve(&schedule, None, None, Options::default())
        .unwrap();
    assert!(base.injection[1].im > schedule[1].q_max);
    assert!(base.injection[2].im < schedule[2].q_min);
    let opts = Options {
        reactive_limits: true,
        ..Options::default()
    };
    let controlled = solver
        .solve(&schedule, Some(&base.voltage), None, opts)
        .unwrap();
    assert_eq!(controlled.limited, [0, 1, 0, 0]);
    assert!(controlled.injection[2].im > schedule[2].q_min);
    assert!((controlled.voltage[2].norm() - schedule[2].vm).abs() < 1e-12);
}

#[test]
fn parallel_branch_screen_keeps_each_status_and_input_order() {
    let lines = vec![
        line(0, 1),
        Branch {
            r: 0.04,
            x: 0.14,
            ..line(0, 1)
        },
        line(1, 2),
    ];
    let grid = Network::new(vec![C::ZERO; 3], lines.clone()).unwrap();
    let schedule = [
        bus(BusType::Slack),
        bus(BusType::Pq),
        Bus {
            p: -0.3,
            q: -0.2,
            ..bus(BusType::Pq)
        },
    ];
    let opts = Options::default();
    let base = PowerFlow::new(&grid)
        .solve(&schedule, None, None, opts)
        .unwrap();
    let cuts = [1, 2, 0, 9, 1];
    let batch = grid.screen(&schedule, &base.voltage, &cuts, opts, 2);
    assert!(matches!(batch[1], Err(Error::Island(2))));
    assert!(matches!(batch[3], Err(Error::Invalid(_))));
    assert_eq!(
        batch[0].as_ref().unwrap().voltage,
        batch[4].as_ref().unwrap().voltage
    );
    for j in [0, 2] {
        let mut after = lines.clone();
        after.remove(cuts[j]);
        let net = Network::new(vec![C::ZERO; 3], after).unwrap();
        let x = batch[j].as_ref().unwrap();
        let s = net.injections(&x.voltage, None).unwrap();
        close(s[1], C::ZERO);
        close(s[2], C::new(-0.3, -0.2));
    }
}

#[test]
fn impedance_and_fault_follow_the_transformed_source() {
    let line = Branch {
        tap: 1.07,
        shift: -0.2,
        ..line(0, 1)
    };
    let grid = Network::new(vec![C::ZERO; 2], vec![line]).unwrap();
    let source = Source {
        bus: 0,
        impedance: C::new(0.03, 0.15),
    };
    let orders = [1., 3., 5., 1.];
    let z = grid.impedance_sweep(&[source], &orders, &[1, 0]).unwrap();
    for (i, &h) in orders.iter().enumerate() {
        let zs = C::new(source.impedance.re, source.impedance.im * h);
        let zl = C::new(line.r, line.x * h);
        close(z[i * 2].value, zl + zs * (1. / line.tap.powi(2)));
        close(z[i * 2 + 1].value, zs);
        assert!(z[i * 2].backward_error < 1e-12);
    }
    let a = polar(line.tap, line.shift);
    let pre = [C::ONE, C::ONE / a];
    for fault_z in [C::ZERO, C::new(0.001, 0.02)] {
        let fault = grid.three_phase_fault(&[source], &pre, 1, fault_z).unwrap();
        close(fault.current, pre[1] / (z[0].value + fault_z));
        close(
            fault.voltage[0],
            pre[0] - source.impedance / a.conj() * fault.current,
        );
        close(fault.voltage[1], fault_z * fault.current);
    }
}

#[test]
fn invalid_topology_schedule_and_frequency_are_rejected() {
    assert!(Network::new(vec![C::ZERO; 3], vec![line(0, 1)]).is_err());
    assert!(Network::new(
        vec![C::ZERO; 2],
        vec![Branch {
            tap: 0.,
            ..line(0, 1)
        }]
    )
    .is_err());
    let grid = Network::new(vec![C::ZERO; 2], vec![line(0, 1)]).unwrap();
    let mut pf = PowerFlow::new(&grid);
    let mut sched = [bus(BusType::Slack); 2];
    let opts = Options::default();
    assert!(pf.solve(&sched, None, None, opts).is_err());
    sched[1] = bus(BusType::Pq);
    assert!(pf
        .solve(&sched, Some(&[C::ONE, C::ZERO]), None, opts)
        .is_err());
    sched[1].p = f64::NAN;
    assert!(pf.solve(&sched, None, None, opts).is_err());
    for h in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(grid
            .impedance_sweep(
                &[Source {
                    bus: 0,
                    impedance: C::ONE
                }],
                &[h],
                &[1]
            )
            .is_err());
    }
    assert!(grid.impedance_sweep(&[], &[1.], &[1]).is_err());
}

#[test]
fn subnormal_ref_and_zero_pq_setpoint_have_a_valid_angle() {
    let grid = Network::new(vec![C::ZERO; 2], vec![line(0, 1)]).unwrap();
    let buses = [
        bus(BusType::Slack),
        Bus {
            vm: 0.,
            ..bus(BusType::Pq)
        },
    ];
    let warm = [C::new(0., 1e-310), C::new(0., 1.)];
    let solution = PowerFlow::new(&grid)
        .solve(&buses, Some(&warm), None, Options::default())
        .unwrap();
    close(solution.voltage[0], C::new(0., 1.));
}

#[test]
fn frequency_model_distinguishes_series_capacitors_and_transformer_legs() {
    let b = Branch {
        r: 0.,
        x: -0.04,
        ..line(0, 1)
    };
    let net = Network::new(vec![C::ZERO; 2], vec![b]).unwrap();
    let src = [Source {
        bus: 0,
        impedance: C::new(0.01, 0.07),
    }];
    let leg = net.impedance_sweep(&src, &[5.], &[1]).unwrap();
    let cap = net
        .impedance_sweep_with_caps(&src, &[5.], &[1], &[0])
        .unwrap();
    close(leg[0].value, C::new(0.01, 0.35 - 0.20));
    close(cap[0].value, C::new(0.01, 0.35 - 0.008));
    assert!(net
        .impedance_sweep_with_caps(&src, &[1.], &[0], &[1])
        .is_err());
    let reactor = Branch {
        charging: -0.2,
        ..line(0, 1)
    }
    .admittance(5.);
    assert!((reactor[0].im + reactor[1].im + 0.02).abs() < 1e-14);
    for h in [1e-160, 2e155] {
        let coefficients = b.admittance(h);
        assert!(coefficients[1].is_finite());
        assert!((coefficients[1].im * b.x * h - 1.).abs() < 1e-12);
    }
}

#[test]
fn driving_point_and_all_bus_faults_match_lu_across_symmetric_woodbury_and_fallback() {
    // 12-bus meshed network: large enough for low-rank phase-shifter Woodbury (4*r < n)
    // and symmetric tests, plus tapped transformers and a series capacitor.
    let n = 12;
    let mut branches = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        branches.push(Branch {
            from: i,
            to: j,
            r: 0.01 + 0.002 * (i as f64),
            x: 0.06 + 0.005 * (i as f64),
            charging: 0.02,
            tap: if i % 4 == 0 { 1.03 } else { 1.0 },
            shift: 0.0,
        });
    }
    // Cross-ties including one series capacitor leg (negative x).
    branches.push(Branch {
        from: 0,
        to: 5,
        r: 0.015,
        x: 0.08,
        charging: 0.01,
        tap: 0.98,
        shift: 0.0,
    });
    let cap_idx = branches.len();
    branches.push(Branch {
        from: 2,
        to: 8,
        r: 0.005,
        x: -0.03,
        charging: 0.0,
        tap: 1.0,
        shift: 0.0,
    });
    let shunts: Vec<C> = (0..n)
        .map(|i| C::new(0.005 * ((i % 3) as f64), 0.02 - 0.01 * ((i % 4) as f64)))
        .collect();
    let sources = [
        Source {
            bus: 0,
            impedance: C::new(0.01, 0.12),
        },
        Source {
            bus: 6,
            impedance: C::new(0.015, 0.18),
        },
    ];
    let all_buses: Vec<usize> = (0..n).collect();
    let initial: Vec<C> = (0..n)
        .map(|i| polar(1.0 + 0.005 * (i as f64), -0.04 * (i as f64)))
        .collect();
    let fault_z = C::new(0.002, 0.015);

    // Case A: strictly complex symmetric (pure ComplexSolver::inv_diag path with native-hsl).
    let sym_net = Network::new(shunts.clone(), branches.clone()).unwrap();
    for order in [1.0, 3.0, 5.0] {
        let diag = sym_net
            .driving_point_impedances_with_caps(&sources, order, &[cap_idx])
            .unwrap();
        let sweep = sym_net
            .impedance_sweep_with_caps(&sources, &[order], &all_buses, &[cap_idx])
            .unwrap();
        for (got, expected) in diag.iter().zip(&sweep) {
            let rel = (*got - expected.value).norm() / expected.value.norm();
            assert!(rel < 1e-12, "sym order={order} rel={rel:e}");
        }
    }
    let faults = sym_net.all_bus_faults(&sources, &initial, fault_z).unwrap();
    for bus in 0..n {
        let single = sym_net
            .three_phase_fault(&sources, &initial, bus, fault_z)
            .unwrap();
        let z_rel = (faults.driving_point[bus] - single.driving_point.value).norm()
            / single.driving_point.value.norm();
        let i_rel = (faults.current[bus] - single.current).norm() / single.current.norm();
        assert!(z_rel < 1e-12 && i_rel < 1e-12, "bus={bus} z_rel={z_rel:e} i_rel={i_rel:e}");
    }

    // Case B: single phase shifter on 12-bus grid (r=2, 4*r=8 < 12 -> Woodbury path).
    let mut ps_branches = branches.clone();
    ps_branches[3].shift = 0.18;
    let ps_net = Network::new(shunts.clone(), ps_branches).unwrap();
    let diag_ps = ps_net.driving_point_impedances(&sources, 1.0).unwrap();
    let sweep_ps = ps_net.impedance_sweep(&sources, &[1.0], &all_buses).unwrap();
    for (got, expected) in diag_ps.iter().zip(&sweep_ps) {
        let rel = (*got - expected.value).norm() / expected.value.norm();
        assert!(rel < 1e-12, "woodbury ps rel={rel:e}");
    }
    let faults_ps = ps_net.all_bus_faults(&sources, &initial, fault_z).unwrap();
    for bus in 0..n {
        let single = ps_net
            .three_phase_fault(&sources, &initial, bus, fault_z)
            .unwrap();
        let i_rel = (faults_ps.current[bus] - single.current).norm() / single.current.norm();
        assert!(i_rel < 1e-12, "woodbury fault bus={bus} i_rel={i_rel:e}");
    }

    // Case C: many phase shifters (4*r >= n -> direct native-lu fallback).
    let mut many_ps = branches.clone();
    for b in many_ps.iter_mut().take(4) {
        b.shift = -0.25;
    }
    let fallback_net = Network::new(shunts.clone(), many_ps).unwrap();
    // Exercise cached symbolic reuse and direct LU fallback with repeated
    // bus requests, repeated frequencies, phase shifters and a capacitor.
    let probes = all_buses.repeat(3);
    for network in [&sym_net, &ps_net, &fallback_net] {
        let orders = [3.0, 1.0, 5.0, 3.0];
        let values = network.impedance_values_with_caps(&sources, &orders, &probes, &[cap_idx]).unwrap();
        let checked = network.impedance_sweep_with_caps(&sources, &orders, &probes, &[cap_idx]).unwrap();
        assert_eq!(values.len(), checked.len());
        for (z, reference) in values.iter().zip(checked) {
            assert!((*z - reference.value).norm() < 1e-11 * reference.value.norm());
            assert!(reference.backward_error < 1e-12);
        }
    }
    let diag_fb = fallback_net.driving_point_impedances(&sources, 1.0).unwrap();
    let sweep_fb = fallback_net
        .impedance_sweep(&sources, &[1.0], &all_buses)
        .unwrap();
    for (got, expected) in diag_fb.iter().zip(&sweep_fb) {
        let rel = (*got - expected.value).norm() / expected.value.norm();
        assert!(rel < 1e-12, "fallback many-ps rel={rel:e}");
    }

    // Case D: extreme 90-degree phase shifter on a bridge where cos(shift)=0 makes Y_sym
    // disconnect bus 1; solver must fall back cleanly to native-lu.
    let quad_line = Branch {
        shift: std::f64::consts::FRAC_PI_2,
        ..line(0, 1)
    };
    let quad_net = Network::new(vec![C::ZERO; 2], vec![quad_line]).unwrap();
    let q_src = [Source {
        bus: 0,
        impedance: C::new(0.02, 0.1),
    }];
    let diag_q = quad_net.driving_point_impedances(&q_src, 1.0).unwrap();
    let sweep_q = quad_net.impedance_sweep(&q_src, &[1.0], &[0, 1]).unwrap();
    for (got, expected) in diag_q.iter().zip(&sweep_q) {
        let rel = (*got - expected.value).norm() / expected.value.norm();
        assert!(rel < 1e-12, "quadrature ps rel={rel:e}");
    }

    // Invalid inputs are rejected cleanly.
    assert!(sym_net.driving_point_impedances(&[], 1.0).is_err());
    assert!(sym_net.driving_point_impedances(&sources, 0.0).is_err());
    assert!(sym_net.driving_point_impedances(&sources, f64::NAN).is_err());
    assert!(sym_net
        .driving_point_impedances_with_caps(&sources, 1.0, &[0])
        .is_err());
    assert!(sym_net
        .all_bus_faults(&sources, &initial[..n - 1], C::ZERO)
        .is_err());
    assert!(sym_net
        .all_bus_faults(&sources, &initial, C::new(f64::NAN, 0.0))
        .is_err());
}

#[test]
fn all_bus_faults_9bus_chain_near_singular_y_sym_matches_lu() {
    // Astra P0 reproducer: 9-bus lossless chain with phase shifter at branch 0
    // and shunt tuned so Y_sym has a ~1e-12 Schur complement while full Y is
    // well-conditioned (cond ~ 799, analytic Z_00 = j / (eps - sin^2(phase))).
    let make_chain = |phase: f64, eps: f64| {
        let mut br = Vec::with_capacity(8);
        br.push(Branch {
            from: 0,
            to: 1,
            r: 0.,
            x: 1.,
            charging: 0.,
            tap: 1.,
            shift: phase,
        });
        for i in 1..8 {
            br.push(Branch {
                from: i,
                to: i + 1,
                r: 0.,
                x: 1.,
                charging: 0.,
                tap: 1.,
                shift: 0.,
            });
        }
        let mut sh = vec![C::ZERO; 9];
        sh[0] = C::new(0., 1. + phase.sin().powi(2) - eps);
        Network::new(sh, br).unwrap()
    };

    let src = [Source {
        bus: 0,
        impedance: C::new(0., 1.),
    }];
    let all_buses: Vec<usize> = (0..9).collect();
    let v0 = vec![C::ONE; 9];

    // Exact headline point: phase = 0.2, eps = 1e-12 -> Z_00 = -25.33601702717j.
    let grid = make_chain(0.2, 1e-12);
    let analytic_z0 = C::new(0., 1. / (1e-12 - 0.2_f64.sin().powi(2)));
    assert!((analytic_z0.im - (-25.336017027170565)).abs() < 1e-9);
    let faults = grid.all_bus_faults(&src, &v0, C::ZERO).unwrap();
    let sweep = grid.impedance_sweep(&src, &[1.], &all_buses).unwrap();
    assert!((faults.driving_point[0] - analytic_z0).norm() < 1e-9);
    assert!((faults.current[0].norm() - (1. / analytic_z0.norm())).abs() < 1e-12);
    for bus in 0..9 {
        let ref_z = sweep[bus].value;
        let scaled = (faults.driving_point[bus] - ref_z).norm() / ref_z.norm().max(1.);
        assert!(scaled < 1e-9, "bus {bus}: scaled err {scaled:e}");
    }

    // Sweep across phases and epsilons covering the near-singular Y_sym transition.
    for phase in [0.2_f64, 0.5, 1.0, 1.5] {
        for p in [4, 8, 12, 15] {
            let eps = 10_f64.powi(-p);
            let g = make_chain(phase, eps);
            let diag = g.driving_point_impedances(&src, 1.).unwrap();
            let reference = g.impedance_sweep(&src, &[1.], &all_buses).unwrap();
            for bus in 0..9 {
                let ref_z = reference[bus].value;
                let scaled = (diag[bus] - ref_z).norm() / ref_z.norm().max(1.);
                assert!(
                    scaled < 1e-9,
                    "phase={phase} eps={eps:e} bus={bus} scaled={scaled:e}"
                );
            }
        }
    }
}

#[test]
fn screen_badly_scaled_parallel_branch_does_not_accept_spurious_zero_step() {
    // Astra P1 #3 reproducer: removing a tiny-reactance tapped branch in parallel
    // with a 0.3 pu line must recompute exact surviving branch currents before
    // accepting zero steps, achieving independent physical residual <= 1e-10.
    let tap = 1.03;
    for p in [6, 9, 12] {
        let x = 10_f64.powi(-p);
        let br = vec![
            Branch {
                from: 0,
                to: 1,
                r: 0.,
                x,
                charging: 0.,
                tap,
                shift: 0.,
            },
            Branch {
                from: 0,
                to: 1,
                r: 0.,
                x: 0.3,
                charging: 0.,
                tap: 1.,
                shift: 0.,
            },
        ];
        let grid = Network::new(vec![C::ZERO; 2], br.clone()).unwrap();
        let v = [C::new(tap, 0.), C::ONE];
        let mut buses = [
            Bus {
                kind: BusType::Slack,
                p: 0.,
                q: 0.,
                vm: tap,
                q_min: -1.,
                q_max: 1.,
            },
            Bus {
                kind: BusType::Pq,
                p: 0.,
                q: -0.0999755859375,
                vm: 1.,
                q_min: -1.,
                q_max: 1.,
            },
        ];
        let mut solver = PowerFlow::new(&grid);
        let opts = Options::default();
        if p != 12 {
            let b0 = solver
                .solve(&buses, Some(&v), None, Options { tolerance: 1., ..opts })
                .unwrap();
            buses[1].q = b0.injection[1].im;
        }
        let sc = grid.screen(&buses, &v, &[0], opts, 1).pop().unwrap().unwrap();
        let ex = solver.solve(&buses, Some(&v), Some(0), opts).unwrap();
        assert!(sc.iterations > 0 || (buses[1].q + 0.1).abs() <= opts.tolerance);
        // Independent per-branch residual on the surviving 0.3 pu line:
        // I_1 = (v1 - v0) / (j * 0.3), S_1 = v1 * I_1^*
        let i1 = (sc.voltage[1] - sc.voltage[0]) / C::new(0., 0.3);
        let s1 = sc.voltage[1] * i1.conj();
        assert!(
            (s1.re - buses[1].p).abs() <= 1e-10 && (s1.im - buses[1].q).abs() <= 1e-10,
            "x={x:e}: physical residual p={:e} q={:e}",
            (s1.re - buses[1].p).abs(),
            (s1.im - buses[1].q).abs()
        );
        let dv = sc
            .voltage
            .iter()
            .zip(&ex.voltage)
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(dv < 1e-10, "x={x:e}: screen vs exact dv={dv:e}");
    }
}

#[test]
fn screen_matches_exact_newton_on_stressed_three_bus_fixtures() {
    // Astra P1 #2 fixtures covering late-pivot failures, active-set divergence,
    // and Broyden basin-hopping on stressed 3-bus grids.
    let cases: Vec<(Vec<Bus>, Vec<Branch>, usize, bool)> = vec![
        // 1083 / 0
        (
            vec![
                Bus { kind: BusType::Slack, p: 0.0, q: 0.0, vm: 1.0, q_min: -1.0, q_max: 1.0 },
                Bus { kind: BusType::Pv, p: 1.7761164636658313, q: 0.0, vm: 0.950556567119939, q_min: -0.9869871280934313, q_max: 0.9763362556111931 },
                Bus { kind: BusType::Pq, p: -1.003949471207337, q: -0.25466108107039553, vm: 1.0, q_min: -0.41082846777669857, q_max: 0.4397400694047716 },
            ],
            vec![
                Branch { from: 0, to: 1, r: 0.011245779643692881, x: 0.06397064311123968, charging: 0.18116346351823998, tap: 1.0969810856884377, shift: -0.14273058448488837 },
                Branch { from: 1, to: 2, r: 0.03515245737011407, x: 0.16505304849878422, charging: 0.3149310111343009, tap: 0.8714490114635641, shift: -0.3788189169439101 },
                Branch { from: 2, to: 0, r: 0.028357384521390996, x: 0.3841325942367258, charging: 0.05462849629290334, tap: 0.9671906489785822, shift: -0.1842884640142689 },
            ],
            0,
            true,
        ),
        // 2461 / 1
        (
            vec![
                Bus { kind: BusType::Slack, p: 0.0, q: 0.0, vm: 1.0, q_min: -1.0, q_max: 1.0 },
                Bus { kind: BusType::Pv, p: 1.420960257686599, q: 0.0, vm: 1.066709418535068, q_min: -0.013016437896971489, q_max: 0.7773869838219827 },
                Bus { kind: BusType::Pq, p: -1.4608022869771513, q: -0.24798804943509414, vm: 1.0, q_min: -0.0302384412352793, q_max: 0.8694290779366253 },
            ],
            vec![
                Branch { from: 0, to: 1, r: 0.008904200044154022, x: 0.05608961994036683, charging: 0.3026493891551161, tap: 0.899391808177063, shift: -0.15258440253327113 },
                Branch { from: 1, to: 2, r: 0.020275861584596058, x: 0.05654678901031069, charging: 0.3670115627154536, tap: 1.053901558562553, shift: -0.1301723083605867 },
                Branch { from: 2, to: 0, r: 0.029957419834567435, x: 0.2717349803310966, charging: 0.3985240722604021, tap: 1.062570096054208, shift: -0.3721291824647522 },
            ],
            1,
            true,
        ),
        // 2555 / 2
        (
            vec![
                Bus { kind: BusType::Slack, p: 0.0, q: 0.0, vm: 1.0, q_min: -1.0, q_max: 1.0 },
                Bus { kind: BusType::Pv, p: 1.746345358097438, q: 0.0, vm: 1.0374678257024423, q_min: -0.06524180362609844, q_max: 0.29659421990048207 },
                Bus { kind: BusType::Pq, p: -0.3574215459669607, q: -0.0051429748891719355, vm: 1.0, q_min: -0.5601895903634342, q_max: 0.9614062120585916 },
            ],
            vec![
                Branch { from: 0, to: 1, r: 0.0459405737445274, x: 0.39713708196106634, charging: 0.1775211128501812, tap: 0.8827030264797359, shift: 0.11702113326534001 },
                Branch { from: 1, to: 2, r: 0.016373072021121874, x: 0.043168110159841094, charging: 0.2539193285173208, tap: 0.8968014954161838, shift: 0.013537531837066652 },
                Branch { from: 2, to: 0, r: 0.04470586346827983, x: 0.18109406083609106, charging: 0.24000800531918476, tap: 0.8788125030088328, shift: -0.05953295629058202 },
            ],
            2,
            true,
        ),
        // 3780 / 0
        (
            vec![
                Bus { kind: BusType::Slack, p: 0.0, q: 0.0, vm: 1.0, q_min: -1.0, q_max: 1.0 },
                Bus { kind: BusType::Pv, p: 0.975082476550351, q: 0.0, vm: 1.02690871449745, q_min: -0.6952248115114478, q_max: 0.10651579031272596 },
                Bus { kind: BusType::Pq, p: -0.20077025027086098, q: -0.1067272438042586, vm: 1.0, q_min: -0.5198733373903485, q_max: 0.9050129097052034 },
            ],
            vec![
                Branch { from: 0, to: 1, r: 0.0116971244109897, x: 0.10863695688163472, charging: 0.3366760494344916, tap: 1.0330997984633645, shift: -0.3011396740186616 },
                Branch { from: 1, to: 2, r: 0.05187149718340848, x: 0.19252475307800257, charging: 0.32702706193202324, tap: 0.9349771026716791, shift: -0.3319758593751761 },
                Branch { from: 2, to: 0, r: 0.03574367217581096, x: 0.4246892133895073, charging: 0.08470661268100961, tap: 1.0981970349339283, shift: -0.13447414470816563 },
            ],
            0,
            true,
        ),
        // 340 / 1
        (
            vec![
                Bus { kind: BusType::Slack, p: 0.0, q: 0.0, vm: 1.0, q_min: -1.0, q_max: 1.0 },
                Bus { kind: BusType::Pv, p: 1.5887056429942432, q: 0.0, vm: 1.0280017584578878, q_min: -0.541203889128934, q_max: 0.8637850428264989 },
                Bus { kind: BusType::Pq, p: -0.6356606565449135, q: -0.029050646144758493, vm: 1.0, q_min: -0.13871966540286385, q_max: 0.021534370612549703 },
            ],
            vec![
                Branch { from: 0, to: 1, r: 0.09124875178672519, x: 0.37628598008549535, charging: 0.35075014470859867, tap: 1.0022081937530127, shift: -0.37738851247598193 },
                Branch { from: 1, to: 2, r: 0.0767188868859517, x: 0.2816172655239793, charging: 0.23493576424837165, tap: 1.1041750012295195, shift: -0.26394092058837354 },
                Branch { from: 2, to: 0, r: 0.13558210671425747, x: 0.3887079963605868, charging: 0.0554612669821541, tap: 0.9578731480872992, shift: -0.3581511922477232 },
            ],
            1,
            false,
        ),
        // 5081 / 2
        (
            vec![
                Bus { kind: BusType::Slack, p: 0.0, q: 0.0, vm: 1.0, q_min: -1.0, q_max: 1.0 },
                Bus { kind: BusType::Pv, p: 1.5030654424487249, q: 0.0, vm: 1.0601056251538248, q_min: -0.15457214003440967, q_max: 0.8709376835654906 },
                Bus { kind: BusType::Pq, p: -0.09114205275873155, q: -0.0978371892257216, vm: 1.0, q_min: -0.4989772412351098, q_max: 0.4754769929838677 },
            ],
            vec![
                Branch { from: 0, to: 1, r: 0.116291244139179, x: 0.3209594240503854, charging: 0.3656455262831193, tap: 1.0513707295111543, shift: -0.12543068422109735 },
                Branch { from: 1, to: 2, r: 0.029002002905218212, x: 0.10012246095113707, charging: 0.3314379763134142, tap: 0.8808334070649296, shift: -0.0026373638846034276 },
                Branch { from: 2, to: 0, r: 0.0016624906548257047, x: 0.054660756575551514, charging: 0.20502143956048832, tap: 0.9969620869609771, shift: 0.23103542079522654 },
            ],
            2,
            true,
        ),
    ];

    for (idx, (buses, br, k, ql)) in cases.into_iter().enumerate() {
        let grid = Network::new(vec![C::ZERO; buses.len()], br).unwrap();
        let opts = Options {
            reactive_limits: ql,
            ..Default::default()
        };
        let base = PowerFlow::new(&grid)
            .solve(&buses, None, None, opts)
            .unwrap();
        let ex = PowerFlow::new(&grid)
            .solve(&buses, Some(&base.voltage), Some(k), opts)
            .unwrap();
        let sc = grid
            .screen(&buses, &base.voltage, &[k], opts, 1)
            .pop()
            .unwrap()
            .unwrap();
        let sc_ex = grid
            .screen_exact(&buses, &base.voltage, &[k], opts, 1)
            .pop()
            .unwrap()
            .unwrap();
        assert_eq!(sc.limited, ex.limited, "fixture {idx}: Q active set mismatch");
        assert_eq!(sc_ex.limited, ex.limited, "fixture {idx}: exact screen Q mismatch");
        let dv = sc
            .voltage
            .iter()
            .zip(&ex.voltage)
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(dv < 1e-8, "fixture {idx}: dv={dv:e}");
        let dv_ex = sc_ex
            .voltage
            .iter()
            .zip(&ex.voltage)
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(dv_ex < 1e-10, "fixture {idx}: exact screen dv={dv_ex:e}");
    }
}
