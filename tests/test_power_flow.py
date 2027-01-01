"""Binding and physical residuals on the bundled MATPOWER cases."""
from __future__ import annotations

import copy
import gc
from pathlib import Path

import numpy as np
import pytest

from native_grid import NG_FEAT_POWER_FLOW, PowerFlow, get_library, read_matpower

CASES = Path(__file__).resolve().parents[1] / "cases"


@pytest.fixture(scope="module")
def case14():
    return read_matpower(CASES / "pglib_opf_case14_ieee.m", formulation="pglib")


def enabled():
    return bool(get_library().ng_abi_features() & NG_FEAT_POWER_FLOW)


requires_pf = pytest.mark.skipif(not enabled(), reason="optional native-lu backend")


def test_optional_power_flow(case14):
    if enabled():
        assert PowerFlow(case14).n == 14
    else:
        with pytest.raises(RuntimeError, match="native-lu"):
            PowerFlow(case14)


def dense_y(g, order, sources, outage=None):
    """Stamp ordered complex terminal currents independently."""
    bs = np.where(g.bs_pu < 0, g.bs_pu/order, g.bs_pu*order)
    y = np.diag(g.gs_pu + 1j*bs)
    for k, (f, t) in enumerate(zip(g.f_idx, g.t_idx)):
        if k == outage:
            continue
        a = g.tap_ratio[k]*np.exp(1j*g.shift_rad[k])
        z = g.r_pu[k] + 1j*g.x_pu[k]*order
        sh = .5j*g.b_pu[k]*order
        y[f, f] += (1/z + sh)/abs(a)**2
        y[t, t] += 1/z + sh
        y[t, f] -= 1/(a*z)
        y[f, t] -= 1/(a.conjugate()*z)
    for i, z in sources.items():
        y[i, i] += 1/(z.real + 1j*z.imag*order)
    return y


@requires_pf
@pytest.mark.parametrize("limits", [False, True])
def test_cold_dispatch_and_threaded_screen(case14, limits):
    point = case14.solve(tol=1.e-9)["point"]
    assert point is not None
    pf = PowerFlow(case14, dispatch=point)
    sol = pf.solve(reactive_limits=True)
    assert sol.ok and sol.mismatch < 1.e-9
    n = pf.n
    ref = point.x[:n]*np.exp(1j*(point.x[n:2*n]-point.x[n+pf.slack]))
    np.testing.assert_allclose(sol.voltage, ref, rtol=0., atol=1.e-7)
    # A cold run must be independent of PQ magnitudes and all solved angles.
    altered = copy.deepcopy(point)
    altered.x[n:2*n] += .2*np.arange(n)
    altered.x[:n][pf.kinds == 1] = .7
    repeat = PowerFlow(case14, dispatch=altered).solve(reactive_limits=True)
    np.testing.assert_array_equal(sol.voltage, repeat.voltage)
    cuts = [*range(pf.m), 1]
    serial = pf.screen(cuts, sol.voltage, reactive_limits=limits)
    parallel = pf.screen(cuts, sol.voltage, threads=3, reactive_limits=limits)
    batch = pf.screen_voltages(cuts, sol.voltage, threads=4, reactive_limits=limits)
    for field in ("status", "iterations", "mismatch", "voltage", "limited", "ok"):
        np.testing.assert_array_equal(getattr(batch, field), [getattr(row, field) for row in serial])
    assert any(r.status == "island" for r in parallel)
    assert sum(r.ok for r in parallel) >= pf.m-2
    assert any(r.limited.any() for r in parallel) == limits
    for k, x, y in zip(cuts, serial, parallel, strict=True):
        assert x.status == y.status
        assert x.iterations == y.iterations
        np.testing.assert_array_equal(x.limited, y.limited)
        if not y.ok:
            assert np.isnan(y.voltage).all() and np.isnan(y.injection).all()
            assert not y.limited.any()
            continue
        np.testing.assert_array_equal(x.voltage, y.voltage)
        s = y.voltage*(dense_y(case14.grid, 1., {}, k)@y.voltage).conj()
        np.testing.assert_allclose(s, y.injection, rtol=0., atol=1.e-10)
        assert np.max(abs((s.real-pf.p_spec)[y.kinds != 3])) < 1.e-9
        assert np.max(abs((s.imag-y.q_spec)[y.kinds == 1])) < 1.e-9
        if limits:
            pv = pf.kinds == 2
            assert (s.imag[pv] >= pf.q_min[pv]-1.e-9).all()
            assert (s.imag[pv] <= pf.q_max[pv]+1.e-9).all()
            bounded = pv & (pf.q_max != pf.q_min)
            assert (y.limited[bounded]*(abs(y.voltage[bounded])-pf.vm_set[bounded]) <= 1.e-9).all()


@requires_pf
def test_harmonic_impedance_and_balanced_fault(case14):
    pf = PowerFlow(case14)
    buses = [2, 0, 7, 2]
    orders = [1., 3., 5., 1.]
    sources = {0: .02+.2j, 2: .013+.12j}
    z, err = pf.impedance_sweep(sources, orders, buses)
    assert np.max(err) < 1.e-12
    for h, row in zip(orders, z):
        expect = np.linalg.inv(dense_y(case14.grid, h, sources))
        np.testing.assert_allclose(row, expect.diagonal()[buses], rtol=0., atol=1.e-12)
    start = np.ones(pf.n, complex)
    result = pf.three_phase_fault(sources, start, 7, .01j)
    np.testing.assert_allclose(result.impedance, expect[7, 7], rtol=0., atol=1.e-12)
    np.testing.assert_allclose(result.voltage, start-expect[:, 7]*result.current, rtol=0., atol=1.e-12)
    assert abs(result.voltage[7] - .01j*result.current) < 1.e-12


@requires_pf
def test_invalid_arguments_and_handle_lifetime(case14):
    original = PowerFlow(case14)
    pf = copy.copy(original)
    del original
    gc.collect()
    with pytest.raises(AttributeError):
        pf.n = 1
    for arg in [dict(initial=np.zeros(pf.n)), dict(initial=np.ones(1)), dict(tol=np.nan),
                dict(outage=pf.m), dict(max_steps=0), dict(max_steps=True)]:
        with pytest.raises(ValueError):
            pf.solve(**arg)
    for buses in [[-1], [1.1], [], [pf.n]]:
        with pytest.raises(ValueError):
            pf.impedance_sweep({0: 1j}, [1.], buses)
    with pytest.raises(ValueError):
        pf.impedance_sweep({0: 0j}, [1.], [1])
    with pytest.raises(ValueError):
        pf.impedance_sweep({0: 1j}, [-1.], [1])
    with pytest.raises(ValueError):
        pf.impedance_sweep({0: 1j}, [3.], [0], series_capacitors=[0])
    with pytest.raises(ValueError):
        pf.screen([0], None)
    with pytest.raises(ValueError):
        pf.screen([0], np.ones(pf.n), threads=True)
    assert np.isfinite(pf.impedance_sweep({0: 1j}, [1.], [1])[0]).all()
    pf.p_spec = np.zeros(2)
    with pytest.raises(ValueError):
        pf.solve()


@requires_pf
@pytest.mark.parametrize(
    "case_name",
    [
        "pglib_opf_case14_ieee.m",
        "pglib_opf_case118_ieee.m",
        "pglib_opf_case300_ieee.m",
        "pglib_opf_case1888_rte.m",
    ],
)
def test_all_bus_driving_point_and_faults_match_lu(case_name):
    case = read_matpower(CASES / case_name, formulation="pglib")
    pf = PowerFlow(case)
    n = pf.n
    gen_buses = sorted(set(int(b) for b in case.grid.gen_bus_idx))
    sources = {b: 0.01 + 0.15j for b in gen_buses}
    v0 = np.exp(1j * np.linspace(-0.2, 0.2, n))
    zf = 0.001 + 0.01j

    z_fast = pf.driving_point_impedances(sources)
    z_lu, berr = pf.impedance_sweep(sources, [1.0], list(range(n)))
    assert np.max(berr) < 1e-12
    if n <= 300:
        # Non-monotone frequencies and bus indices, including repetitions.
        probes = [n - 1, *range(n), 0]
        orders = [3., 1., 5., 3.]
        z_checked, errors = pf.impedance_sweep(sources, orders, probes)
        values = pf.impedance_sweep(sources, orders, probes, return_error=False)
        np.testing.assert_allclose(values, z_checked, rtol=2e-11, atol=1e-13)
        assert np.max(errors) < 1e-12
    rel = np.max(np.abs(z_fast - z_lu[0]) / np.abs(z_lu[0]))
    assert rel < 1e-12, f"{case_name}: max relative error {rel:e}"

    faults = pf.all_bus_faults(sources, v0, zf)
    np.testing.assert_allclose(faults.impedance, z_lu[0], rtol=1e-12, atol=0.0)
    expect_i = v0 / (z_lu[0] + zf)
    np.testing.assert_allclose(faults.current, expect_i, rtol=1e-12, atol=0.0)
    # Cross-check against full single-bus three_phase_fault on sample buses.
    for bus in (0, n // 2, n - 1):
        single = pf.three_phase_fault(sources, v0, bus, zf)
        assert abs(faults.impedance[bus] - single.impedance) / abs(single.impedance) < 1e-12
        assert abs(faults.current[bus] - single.current) / abs(single.current) < 1e-12


@requires_pf
def test_driving_point_harmonics_and_invalid_inputs(case14):
    pf = PowerFlow(case14)
    sources = {0: 0.02 + 0.2j, 2: 0.013 + 0.12j}
    for order in (1.0, 3.0, 5.0):
        z_diag = pf.driving_point_impedances(sources, order=order)
        expect = np.linalg.inv(dense_y(case14.grid, order, sources)).diagonal()
        np.testing.assert_allclose(z_diag, expect, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError):
        pf.driving_point_impedances({}, order=1.0)
    with pytest.raises(ValueError):
        pf.driving_point_impedances(sources, order=0.0)
    with pytest.raises(ValueError):
        pf.driving_point_impedances(sources, order=3.0, series_capacitors=[0])
    with pytest.raises(ValueError):
        pf.all_bus_faults(sources, np.ones(pf.n - 1, dtype=np.complex128))
    with pytest.raises(ValueError):
        pf.all_bus_faults(sources, np.ones(pf.n, dtype=np.complex128), complex(np.nan, 0.0))


@requires_pf
@pytest.mark.parametrize("limits", [False, True])
def test_exact_mode_matches_default_n1(case14, limits):
    point = case14.solve(tol=1.e-9)["point"]
    assert point is not None
    pf = PowerFlow(case14, dispatch=point)
    base = pf.solve(reactive_limits=limits)
    assert base.ok
    cuts = list(range(pf.m))

    fast_rows = pf.screen(cuts, base.voltage, threads=2, reactive_limits=limits)
    exact_rows = pf.screen(cuts, base.voltage, threads=2, reactive_limits=limits, exact=True)
    exact_v = pf.screen_voltages(cuts, base.voltage, threads=2, reactive_limits=limits, exact=True)

    for k, (f, e) in enumerate(zip(fast_rows, exact_rows, strict=True)):
        assert f.status == e.status == exact_v.status[k]
        np.testing.assert_array_equal(f.limited, e.limited)
        np.testing.assert_array_equal(e.limited, exact_v.limited[k])
        if f.ok:
            np.testing.assert_allclose(f.voltage, e.voltage, rtol=0.0, atol=1e-10)
            np.testing.assert_allclose(f.injection, e.injection, rtol=0.0, atol=1e-9)
            np.testing.assert_array_equal(e.voltage, exact_v.voltage[k])

    # Single-outage solve(..., exact=True) matches default solve(..., exact=False).
    for k in (0, 1, 2):
        s_fast = pf.solve(initial=base.voltage, outage=k, reactive_limits=limits)
        s_exact = pf.solve(initial=base.voltage, outage=k, reactive_limits=limits, exact=True)
        assert s_fast.status == s_exact.status
        if s_fast.ok:
            np.testing.assert_allclose(s_fast.voltage, s_exact.voltage, rtol=0.0, atol=1e-10)
            np.testing.assert_array_equal(s_fast.limited, s_exact.limited)
