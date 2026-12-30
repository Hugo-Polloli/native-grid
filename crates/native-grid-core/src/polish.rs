// Copyright (c) 2026 Hugo Polloli
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Last-iterate refinement for the hard single-period polar AC problem.
//!
//! A short branch can amplify a few ulps of a nodal price into a visible
//! voltage stationarity error. At fixed voltages the error is affine in
//! the prices. Relax one price at a time against the corresponding row of
//! the power-balance Jacobian. This only proposes a new point. The caller
//! must independently audit every primal and dual residual before use.

use crate::audit::{
    accumulate, product_difference, series_factors, valid_admittance, valid_bus, valid_interval,
    valid_pi,
};

#[derive(Clone, Copy, Default)]
struct Entry {
    bus: usize,
    // Coefficients of P and Q prices in [dL/dVm, dL/dVa].
    derivative: [[f64; 2]; 2],
}

impl Entry {
    fn add(&mut self, other: Self) {
        for (row, delta) in self.derivative.iter_mut().zip(other.derivative) {
            row[0] += delta[0];
            row[1] += delta[1];
        }
    }
}

fn relax(row: &[Entry], price: &mut f64, y: &mut [[f64; 2]], side: usize, tol: f64) {
    let (mut dot, mut norm, mut peak) = (0., 0., 0.0_f64);
    for term in row {
        let [v, a] = term.derivative[side];
        let [ev, ea] = y[term.bus];
        dot += v * ev + a * ea;
        norm += v * v + a * a;
        peak = peak.max(ev.abs()).max(ea.abs());
    }
    if peak <= 0.25 * tol || norm < 1e-8 || !norm.is_finite() || !dot.is_finite() {
        return;
    }
    // Use the rounded increment in the residual update. This matters when
    // a large LMP is multiplied by a very high branch admittance.
    let old = *price;
    *price += (-dot / norm).clamp(-0.2 * tol, 0.2 * tol);
    let delta = *price - old;
    if delta != 0. {
        for term in row {
            let [v, a] = term.derivative[side];
            y[term.bus][0] += v * delta;
            y[term.bus][1] += a * delta;
        }
    }
}

fn series_power(
    [r, x, b, tap, shift, _]: [f64; 6],
    vf: f64,
    vt: f64,
    af: f64,
    at: f64,
) -> [(f64, f64); 2] {
    // Rotate into the to-bus frame. Compute the current from the
    // voltage drop, with charging current kept separate at each end.
    let tau = if tap == 0. { 1. } else { tap };
    let fr = vf / tau;
    let angle = crate::audit::series_angle(af, at, shift);
    let half = (0.5 * angle).sin();
    let dx = (-tau).mul_add(vt, vf) / tau - 2. * fr * half * half;
    let dy = fr * angle.sin();
    let (r, x, den) = series_factors(r, x);
    let ir = (r * dx + x * dy) / den;
    let ii = (r * dy - x * dx) / den;
    [
        (
            (vt + dx) * ir + dy * ii,
            dy * ir - (vt + dx) * ii - 0.5 * b * fr * fr,
        ),
        (-vt * ir, vt * (ii - 0.5 * b * vt)),
    ]
}

/// Propose a hard AC-OPF correction in original bus and branch order.
/// The generator table contains scaled quadratic and linear coefficients.
/// Only interior reactive generation, balance prices and active bound
/// multipliers can change. Voltage, active power, and branch duals are fixed.
/// The return value reports valid input dimensions, never convergence.
#[allow(clippy::too_many_arguments)]
pub fn polish_hard(
    ends: &[[usize; 2]],
    buses: &[[f64; 6]],
    lines: &[[f64; 9]],
    pi: &[[f64; 6]],
    gens: &[[f64; 7]],
    load: &[[f64; 2]],
    bus: &mut [[f64; 6]],
    gen: &mut [[f64; 4]],
    thermal: &[[f64; 2]],
    angle: &[f64],
    tol: f64,
) -> Result<(), &'static str> {
    let n = buses.len();
    let m = lines.len();
    if n == 0
        || m == 0
        || gens.is_empty()
        || bus.len() != n
        || load.len() != n
        || gen.len() != gens.len()
        || ends.len() != m
        || pi.len() != m
        || !pi.iter().all(valid_pi)
        || !buses.iter().all(valid_bus)
        || !lines.iter().all(valid_admittance)
        || thermal
            .iter()
            .flatten()
            .chain(angle)
            .chain(load.iter().flatten())
            .any(|x| !x.is_finite())
        || thermal.len() != m
        || angle.len() != m
        || ends.iter().flatten().any(|&i| i >= n)
        || gens.iter().any(|&[id, p0, p1, q0, q1, c2, c1]| {
            id < 0.
                || id.fract() != 0.
                || id as usize >= n
                || !valid_interval(p0, p1)
                || !valid_interval(q0, q1)
                || !(c2.is_finite() && c1.is_finite())
        })
        || bus
            .iter()
            .any(|b| b[0] <= 0. || !b.iter().all(|v| v.is_finite()))
        || gen.iter().flatten().any(|v| !v.is_finite())
        || !(tol.is_finite() && tol > 0. && tol <= 1e-7)
    {
        return Err("invalid hard AC refinement buffers or tolerance");
    }
    let mut jac = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut q_res = Vec::with_capacity(n);
    let mut tails = vec![[0.; 3]; n];
    for (i, &[v, _, lp, lq, _, _]) in bus.iter().enumerate() {
        let [gs, bs, ..] = buses[i];
        let v2 = v * v;
        jac.push(vec![Entry {
            bus: i,
            derivative: [[-2. * gs * v, 0.], [2. * bs * v, 0.]],
        }]);
        y.push([-2. * (lp * (gs * v2) + lq * (-bs * v2)), 0.]);
        q_res.push(-load[i][1] + bs * v2);
    }
    for (g, point) in gens.iter().zip(gen.iter()) {
        let i = g[0] as usize;
        accumulate(&mut q_res[i], &mut tails[i][2], point[1]);
    }
    for (e, &[f, t]) in ends.iter().enumerate() {
        let [gff, bff, gft, bft, gtt, btt, gtf, btf, _] = lines[e];
        let [vf, af, ..] = bus[f];
        let [vt, at, ..] = bus[t];
        let (s, c) = (af - at).sin_cos();
        let terminal = series_power(pi[e], vf, vt, af, at);
        let product = vf * vt;
        // Use the physical series voltage drop for the price residual.
        // The stored matrix suffices for the coordinate search direction.
        let [(pf, qf), (pt, qt)] = terminal;
        let [muf, mut_] = if pi[e][5].is_finite() {
            thermal[e]
        } else {
            [0.; 2]
        };
        let [r, x, b, tau, ..] = pi[e];
        let tap = if tau == 0. { 1. } else { tau };
        let vr = vf / tap;
        let dv2 = ((-tap).mul_add(vt, vf) / tap) * (vr + vt);
        let pr = -bus[f][2] + 2. * muf * pf;
        let qr = bus[f][3] - 2. * muf * qf;
        let ps = -bus[t][2] + 2. * mut_ * pt;
        let qs = bus[t][3] - 2. * mut_ * qt;
        let dp = bus[t][2] - bus[f][2] + 2. * product_difference(muf, pf, mut_, pt);
        let dq = bus[f][3] - bus[t][3] - 2. * product_difference(muf, qf, mut_, qt);
        let ar = pr.mul_add(dv2, dp * vt * vt);
        let ai = qr.mul_add(dv2, dq * vt * vt);
        let (r, x, den) = series_factors(r, x);
        let dr = product_difference(r, ar, x, ai) / den + 0.5 * b * ai;
        let di = product_difference(x, ar, -r, ai) / den - 0.5 * b * ar;
        let shared = product_difference(pr, pf, qr, qf) + product_difference(ps, pt, qs, qt);
        let turn = product_difference(ps, qt, pr, qf) + product_difference(qs, pt, qr, pf);
        for (i, sign) in [(f, 1.), (t, -1.)] {
            accumulate(&mut y[i][0], &mut tails[i][0], sign * dr);
            accumulate(&mut y[i][0], &mut tails[i][0], shared);
            accumulate(&mut y[i][1], &mut tails[i][1], sign * di);
            accumulate(&mut y[i][1], &mut tails[i][1], sign * turn);
            accumulate(&mut y[i][1], &mut tails[i][1], sign * angle[e]);
        }
        for (side, i, j, v, w, g, b, r, h, sd) in [
            (0, f, t, vf, vt, gff, bff, gft, bft, s),
            (1, t, f, vt, vf, gtt, btt, gtf, btf, -s),
        ] {
            let br = g * v * v;
            let bi = -b * v * v;
            let cr = product * (r * c + h * sd);
            let ci = product * (r * sd - h * c);
            let (_, q) = terminal[side];
            accumulate(&mut q_res[i], &mut tails[i][2], -q);
            jac[i][0].add(Entry {
                bus: i,
                derivative: [[-(2. * br + cr) / v, ci], [-(2. * bi + ci) / v, -cr]],
            });
            jac[i].push(Entry {
                bus: j,
                derivative: [[-cr / w, -ci], [-ci / w, cr]],
            });
        }
    }
    // Merging parallel lines before forming squared norms preserves their
    // cross terms. Mask fixed coordinates such as the slack angle.
    for (i, row) in jac.iter_mut().enumerate() {
        q_res[i] += tails[i][2];
        y[i][0] = (y[i][0] + tails[i][0]) / bus[i][0] + bus[i][4];
        y[i][1] = (y[i][1] + tails[i][1]) + bus[i][5];
        if !q_res[i].is_finite() || !y[i].iter().all(|v| v.is_finite()) {
            return Err("nonfinite physical residual");
        }
        row.sort_unstable_by_key(|e| e.bus);
        row.dedup_by(|a, b| {
            if a.bus != b.bus {
                return false;
            }
            b.add(*a);
            true
        });
        for term in row {
            let [_, _, vmin, vmax, amin, amax] = buses[term.bus];
            if vmax - vmin <= 1e-9 {
                term.derivative[0][0] = 0.;
                term.derivative[1][0] = 0.;
            }
            if amax - amin <= 1e-9 {
                term.derivative[0][1] = 0.;
                term.derivative[1][1] = 0.;
            }
        }
        if buses[i][3] - buses[i][2] <= 1e-9 {
            y[i][0] = 0.;
        }
        if buses[i][5] - buses[i][4] <= 1e-9 {
            y[i][1] = 0.;
        }
    }
    for _ in 0..10 {
        for side in 0..2 {
            for (i, row) in jac.iter().enumerate() {
                relax(row, &mut bus[i][2 + side], &mut y, side, tol);
            }
        }
        for ((b, err), bounds) in bus.iter_mut().zip(y.iter_mut()).zip(buses) {
            let target = b[4] - err[0];
            let at_upper = target >= 0. && (b[0] - bounds[3]).abs() < 0.5 * tol;
            let at_lower = target <= 0. && (b[0] - bounds[2]).abs() < 0.5 * tol;
            if (at_upper || at_lower) && err[0].abs() < 1e-6 {
                b[4] = target;
                err[0] = 0.;
            }
        }
        if y.iter().flatten().all(|x| x.abs() <= 0.25 * tol) {
            break;
        }
    }
    for (&[idx, pmin, pmax, qmin, qmax, c2, c1], point) in gens.iter().zip(gen.iter_mut()) {
        let i = idx as usize;
        let [p, q, mp, mq] = point;
        let adjusted = *q - q_res[i];
        // Q is cost-free in this model. Stay strictly inside both limits.
        if q_res[i].abs() < 1e-6 && adjusted > qmin + 1e-6 && adjusted < qmax - 1e-6 {
            *q = adjusted;
            q_res[i] = 0.;
        }
        for (x, lo, hi, grad, z) in [
            (*p, pmin, pmax, 2. * c2 * (*p) + c1 + bus[i][2], mp),
            (*q, qmin, qmax, bus[i][3], mq),
        ] {
            if ((x - lo).abs() < 0.5 * tol && grad >= 0.)
                || ((hi - x).abs() < 0.5 * tol && grad <= 0.)
            {
                *z = -grad;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::audit::audit_ac_opf;

    #[test]
    fn congested_short_line_rejects_lost_stationarity_with_nonzero_prices() {
        // B = 2^30, a = 2^-27.  Direct cos(a) rounds to 1.  The
        // flow is 8 + j*2^-25 on the from side to binary64 precision.
        // On this binding line, prices and thermal multipliers leave
        // a common unit Q price. The voltage derivative is -2*Q.
        let b = 2f64.powi(30);
        let a = 2f64.powi(-27);
        let q = 2f64.powi(-25);
        let buses = [[0., 0., 0.9, 1.1, 0., 0.], [0., 0., 0.9, 1.1, -a, -a]];
        let load = [[-8., -q], [8., -q]];
        let solution = [[1., 0., 8., 1. + q, 0., 0.], [1., -a, -8., 1. + q, 0., 0.]];
        let pi = crate::audit::audit_pi(
            &[[0, 1]],
            &buses,
            &[[0., 1. / b, 0., 1., 0., 64.]],
            &[[-1., 1.]],
            &[[0.; 8]],
            1.,
            &load,
            &solution,
            &[[0.; 4]],
            &[[0.5, 0.5]],
            &[0.],
            1e-9,
        );
        let matrix = audit_ac_opf(
            &[[0, 1]],
            &buses,
            &[[0., -b, 0., b, 0., -b, 0., b, 64.]],
            &[[-1., 1.]],
            &[[0.; 8]],
            1.,
            &load,
            &solution,
            &[[0.; 4]],
            &[[0.5, 0.5]],
            &[0.],
            None,
            None,
            None,
            None,
            1e-9,
        );
        for audit in [pi, matrix] {
            assert!(audit.pf < 1e-12 && audit.fb_line < 1e-12, "{audit:?}");
            assert!(
                !audit.ok && (audit.stationarity - 2. * q).abs() < 2e-14,
                "{audit:?}"
            );
        }
    }

    #[test]
    fn small_price_step_on_congested_short_line_survives_a_matrix_roundoff() {
        let b = 2f64.powi(30);
        let a = 2f64.powi(-27);
        let q = 2f64.powi(-25);
        let buses = [[0., 0., 0.9, 1.1, 0., 0.], [0., 0., 0.9, 1.1, -a, -a]];
        let load = [[-8., -q], [8., -q]];
        let mut bus = [
            [1., 0., 8., 0.125 + q, 0., 0.],
            [1., -a, -8., 0.125 + q, 0., 0.],
        ];
        let mut gen = [[0.; 4]];
        let pi = [[0., 1. / b, 0., 1., 0., 64.]];
        let thermal = [[0.5, 0.5]];
        let audit = |sol: &[[f64; 6]], unit: &[[f64; 4]]| {
            crate::audit::audit_pi(
                &[[0, 1]],
                &buses,
                &pi,
                &[[-1., 1.]],
                &[[0.; 8]],
                1.,
                &load,
                sol,
                unit,
                &thermal,
                &[0.],
                1e-9,
            )
        };
        let start = audit(&bus, &gen);
        assert!(!start.ok && (start.stationarity - 0.25 * q).abs() < 2e-14);
        // The raw pi rating governs this proposal, even when the search
        // direction is taken from a matrix with no rating attached.
        polish_hard(
            &[[0, 1]],
            &buses,
            &[[0., -b, 0., b, 0., -b, 0., b, f64::INFINITY]],
            &pi,
            &[[0.; 7]],
            &load,
            &mut bus,
            &mut gen,
            &thermal,
            &[0.],
            1e-9,
        )
        .unwrap();
        let end = audit(&bus, &gen);
        assert!(end.ok, "{end:?} {bus:?}");
        assert!(bus[0][2] < 8. && bus[1][2] > -8.);
        assert_eq!(
            [bus[0][0], bus[0][1], bus[1][0], bus[1][1]],
            [1., 0., 1., -a]
        );
    }

    #[test]
    fn invalid_inputs_never_become_zero_residuals() {
        let check = |tol, load, gen, ends, pi| {
            crate::audit::audit_pi(
                &[ends],
                &[[0., 0., 0.9, 1.1, -1., 1.]; 2],
                &[pi],
                &[[-1., 1.]],
                &[gen],
                1.,
                &[[load, 0.], [0., 0.]],
                &[[1., 0., 0., 0., 0., 0.]; 2],
                &[[0.; 4]],
                &[[0.; 2]],
                &[0.],
                tol,
            )
        };
        let y = [0., 0.1, 0., 0., 0., 1.];
        assert!(check(1e-9, 0., [0.; 8], [0, 1], y).ok);
        for bad in [0., -1., f64::INFINITY, f64::NAN] {
            assert!(!check(bad, 0., [0.; 8], [0, 1], y).ok);
        }
        assert!(!check(1e-9, f64::NAN, [0.; 8], [0, 1], y).ok);
        assert!(!check(1e-9, 0., [0.; 8], [0, 2], y).ok);
        for id in [-1., 0.5, 2., f64::NAN] {
            let mut gen = [0.; 8];
            gen[0] = id;
            assert!(!check(1e-9, 0., gen, [0, 1], y).ok);
        }
        for (i, x) in [(1, 0.), (3, -1.), (4, f64::NAN), (5, -1.)] {
            let mut invalid = y;
            invalid[i] = x;
            assert!(!check(1e-9, 0., [0.; 8], [0, 1], invalid).ok);
        }
    }

    #[test]
    fn rejects_invalid_polish_data_before_changing_the_point() {
        let try_with = |b, y, g| {
            let orig = [[1., 0., 0., 0., 0., 0.]; 2];
            let mut bus = orig;
            let mut gen = [[0.; 4]];
            let out = polish_hard(
                &[[0, 1]],
                &[b; 2],
                &[y],
                &[[0., 0.1, 0., 0., 0., 1.]],
                &[g],
                &[[0.; 2]; 2],
                &mut bus,
                &mut gen,
                &[[0.; 2]],
                &[0.],
                1e-9,
            );
            if out.is_err() {
                assert_eq!(bus, orig);
                assert_eq!(gen, [[0.; 4]]);
            }
            out
        };
        let b = [0., 0., 0.9, 1.1, f64::NEG_INFINITY, f64::INFINITY];
        let y = [0., -10., 0., 10., 0., -10., 0., 10., f64::INFINITY];
        let g = [0., -1., 1., -1., 1., 1., 1.];
        assert!(try_with(b, y, g).is_ok());
        for i in 0..b.len() {
            let mut v = b;
            v[i] = f64::NAN;
            assert!(try_with(v, y, g).is_err());
        }
        for i in 0..y.len() {
            let mut v = y;
            v[i] = f64::NAN;
            assert!(try_with(b, v, g).is_err());
        }
        for i in 0..g.len() {
            let mut v = g;
            v[i] = f64::NAN;
            assert!(try_with(b, y, v).is_err());
        }
    }

    #[test]
    fn extreme_finite_impedances_preserve_a_flat_zero_injection_point() {
        for x in [1e-180, 1e180] {
            let report = crate::audit::audit_pi(
                &[[0, 1]],
                &[[0., 0., 0.9, 1.1, -1., 1.]; 2],
                &[[0., x, 0., 0., 0., 1.]],
                &[[-1., 1.]],
                &[[0.; 8]],
                1.,
                &[[0.; 2]; 2],
                &[[1., 0., 0., 0., 0., 0.]; 2],
                &[[0.; 4]],
                &[[0.; 2]],
                &[0.],
                1e-9,
            );
            assert!(report.ok && report.kkt == 0.);
        }
    }

    #[test]
    fn projected_multipliers_respect_bound_direction_and_fixed_injections() {
        for (p, price) in [(0., 1.), (1., -1.)] {
            let mut state = [[1., 0., price, 0., 0., 0.]; 2];
            let mut dispatch = [[p, 0., 0., 0.]];
            polish_hard(
                &[[0, 1]],
                &[[0., 0., 1., 1., 0., 0.]; 2],
                &[[0., -10., 0., 10., 0., -10., 0., 10., 1.]],
                &[[0., 0.1, 0., 1., 0., 1.]],
                &[[0., 0., 1., 0., 0., 0., 0.]],
                &[[p, 1e-8], [0., 0.]],
                &mut state,
                &mut dispatch,
                &[[0.; 2]],
                &[0.],
                1e-9,
            )
            .unwrap();
            assert_eq!(dispatch[0], [p, 0., -price, 0.]);
        }
    }

    #[test]
    fn phase_shifted_short_transformer_retains_charging_and_terminal_losses() {
        // Reference terminal powers computed in a 160-bit complex voltage
        // frame from the same binary64 inputs and an exact 30 degree shift.
        let line = [2e-9, 1e-8, 0.08, 1.125, 30., 4.];
        let (af, at) = (0.5, -0.0235987855982989);
        let [(pf, qf), (pt, qt)] = series_power(line, 1.125, 1., af, at);
        let expected = [
            0.9615384651465239,
            -0.23230768802930474,
            -0.9615384632234469,
            0.1523076976446894,
        ];
        for (x, y) in [pf, qf, pt, qt].into_iter().zip(expected) {
            assert!((x - y).abs() < 5e-14, "{x} vs {y}");
        }
        let [p, q, u, v] = expected;
        let audit = crate::audit::audit_pi(
            &[[0, 1]],
            &[[0., 0., 0.9, 1.2, -1., 1.]; 2],
            &[line],
            &[[-1., 1.]],
            &[[0.; 8]],
            1.,
            &[[-p, -q], [-u, -v]],
            &[[1.125, af, 0., 0., 0., 0.], [1., at, 0., 0., 0., 0.]],
            &[[0.; 4]],
            &[[0.; 2]],
            &[0.],
            1e-12,
        );
        assert!(audit.ok && audit.pf < 5e-14, "{audit:?}");
    }

    #[test]
    fn short_branch_retains_reactive_flow_below_one_ulp_of_cosine() {
        // At unit voltage on a purely reactive line, Q = B * (1 - cos(a)).
        // Here cos(a) rounds to 1, but B*a^2/2 is 5e-7 per unit.
        let b = 1e12;
        let a = 1e-9;
        let check = |q: f64| {
            audit_ac_opf(
                &[[0, 1]],
                &[[0., 0., 0.9, 1.1, 0., 0.], [0., 0., 0.9, 1.1, -1., 1.]],
                &[[0., -b, 0., b, 0., -b, 0., b, f64::INFINITY]],
                &[[-1., 1.]],
                &[[0.; 8]],
                1.,
                &[[-1000., -q], [1000., -q]],
                &[[1., 0., 0., 0., 0., 0.], [1., -a, 0., 0., 0., 0.]],
                &[[0.; 4]],
                &[[0.; 2]],
                &[0.],
                None,
                None,
                None,
                None,
                1e-9,
            )
        };
        let balanced = check(5e-7);
        assert!(balanced.ok && balanced.pf < 1e-11, "{balanced:?}");
        let wrong = check(0.);
        assert!(!wrong.ok && wrong.pf > 4.99e-7);
    }

    #[test]
    fn parallel_lines_price_correction_preserves_voltages_and_active_generation() {
        let ends = [[0, 1], [1, 0]];
        let buses = [[0., 0., 0.95, 1.05, 0., 0.], [0., 0., 0.95, 1.05, -1., 1.]];
        let lines = [100_000., -10_000.].map(|b| [0., -b, 0., b, 0., -b, 0., b, 1.]);
        let gen_data = [[0., -1., 1., -1., 1., 0., 0.]];
        let load = [[0., 0.], [0., 0.]];
        let mut bus = [[1., 0., 0., 0., 0., 0.], [1., 0., 1e-11, -1e-11, 0., 0.]];
        let mut gen = [[0., 2e-8, 0., 0.]];
        let check = |bus: &[[f64; 6]], gen: &[[f64; 4]]| {
            audit_ac_opf(
                &ends,
                &buses,
                &lines,
                &[[-1., 1.]; 2],
                &[[0., -1., 1., -1., 1., 0., 0., 0.]],
                1.,
                &load,
                bus,
                gen,
                &[[0.; 2]; 2],
                &[0.; 2],
                None,
                None,
                None,
                None,
                1e-9,
            )
        };
        let before = check(&bus, &gen);
        assert!(!before.ok && before.pf > 1e-8 && before.stationarity > 1e-7);
        polish_hard(
            &ends,
            &buses,
            &lines,
            &[[0., 1e-5, 0., 1., 0., 1.], [0., -1e-4, 0., 1., 0., 1.]],
            &gen_data,
            &load,
            &mut bus,
            &mut gen,
            &[[0.; 2]; 2],
            &[0.; 2],
            1e-9,
        )
        .unwrap();
        let after = check(&bus, &gen);
        assert!(after.ok && after.kkt < 1e-9, "{after:?}");
        assert_eq!(gen[0][0], 0.);
        for row in bus {
            assert_eq!(row[..2], [1., 0.]);
        }
    }
}
