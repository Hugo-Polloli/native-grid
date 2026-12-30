"""Sensitivity checks against newly solved hard AC problems."""
from pathlib import Path

import numpy as np
import pytest

from native_grid import NG_FEAT_SELECTED_INV, OpfSolver, OtsAnalyzer, get_library, load_matpower, read_matpower

CASES = Path(__file__).resolve().parents[1] / "cases"
ENABLED = bool(get_library().ng_abi_features() & NG_FEAT_SELECTED_INV)


def point(grid, bounds, demand, tol=1e-10):
    result = OpfSolver(grid, bounds).solve(demand, tol=tol)
    assert result["ok"], result["audit"]
    return result["point"]


def test_second_order_requires_a_matching_optimum():
    g, bounds, d = load_matpower(CASES / "pglib_opf_case14_ieee.m")
    pt = point(g, bounds, d)
    ots = OtsAnalyzer(g)
    if not ENABLED:
        with pytest.raises(RuntimeError, match="native-hsl"):
            ots.second_order_sensitivity(pt, d, bounds)
        return
    with pytest.raises(ValueError, match="hard AC"):
        ots.second_order_sensitivity(pt, d + 0.001, bounds)
    with pytest.raises(ValueError, match="demand"):
        ots.second_order_sensitivity(pt, d[:-1], bounds)


def test_case_sensitivities_require_a_point_and_backend():
    case = read_matpower(CASES / "pglib_opf_case118_ieee.m", formulation="pglib")
    with pytest.raises(ValueError, match="converged"):
        case.sensitivities(None)
    with pytest.raises(ValueError, match="converged"):
        case.sensitivities({"ok": False, "point": None})
    with pytest.raises(TypeError, match="OpfPoint"):
        case.sensitivities({"ok": True})
    with pytest.raises(TypeError, match="OpfPoint"):
        case.sensitivities(123)
    if not ENABLED:
        with pytest.raises(RuntimeError, match="native-hsl"):
            case.sensitivities(case.solve())
        with pytest.raises(RuntimeError, match="native-hsl"):
            case.sensitivities(case.solve()["point"])


@pytest.mark.skipif(not ENABLED, reason="optional native-hsl backend")
def test_case_sensitivities_accepts_solve_result_dict():
    case = read_matpower(CASES / "pglib_opf_case118_ieee.m", formulation="pglib")
    solution = case.solve(tol=1.e-9)
    from_result = case.sensitivities(solution)
    from_point = case.sensitivities(solution["point"])
    assert from_result.buses == from_point.buses
    assert from_result.lines == from_point.lines
    assert from_result.ranked_openings == from_point.ranked_openings
    with pytest.raises(ValueError, match="converged"):
        case.sensitivities(dict(solution, ok=False))


@pytest.mark.skipif(not ENABLED, reason="optional native-hsl backend")
def test_matpower_bus_and_line_responses_in_source_units():
    case = read_matpower(CASES / "pglib_opf_case118_ieee.m", formulation="pglib")
    solution = case.solve(tol=1.e-9)
    s = case.sensitivities(solution["point"])
    bus, line = s.buses[1], s.line(49, 69)
    assert line == s.line(69, 49) == s.lines[105]
    assert line.d_cost_d_mva < 0.
    assert s.lines[0].d_cost_d_mva == 0.
    assert not any(e.is_bridge for e in s.ranked_openings)
    with pytest.raises(ValueError, match="parallel"):
        s.line(42, 49)
    with pytest.raises(KeyError):
        s.line(1, 2000)

    grid, bounds = case.grid, case.bounds
    j = int(np.flatnonzero(case.bus[case.bus_rows, 0] == 1).item())
    k = int(np.flatnonzero(case.branch_rows == line.row).item())
    h = .001

    def at(delta):
        dp, dq = case.demand.copy(), case.demand.copy()
        dp[j] += delta/grid.base_mva
        dq[grid.nb+j] += delta/grid.base_mva
        price = -point(grid, bounds, dp).lam_g[j]*grid.cost_scale/grid.base_mva
        vm = point(grid, bounds, dq).x[j]
        extra = grid.copy()
        extra.rate_a[k] += delta/grid.base_mva
        extra.rate_a_sq[k] = extra.rate_a[k]**2
        out = OpfSolver(extra, bounds).solve(case.demand, tol=1.e-10)
        assert out["ok"], out["audit"]
        return np.array([price, vm, out["audit"]["cost"]])

    slope = (at(h) - at(-h))/(2*h)
    np.testing.assert_allclose(slope, [bus.d_lmp_d_mw, bus.d_vm_d_mvar, line.d_cost_d_mva],
                               atol=1e-8, rtol=2e-5)
    raw = OtsAnalyzer(grid).second_order_sensitivity(solution["point"], case.demand, bounds)
    assert line.switching_curvature == raw["curvature"][k]
    assert line.d_cost_d_admittance_scale == raw["g_adm"][k]
    assert line.predicted_delta_cost == 0.5*line.switching_curvature - line.d_cost_d_admittance_scale


@pytest.mark.skipif(not ENABLED, reason="optional native-hsl backend")
@pytest.mark.parametrize("stem", ["14_ieee", "118_ieee"])
def test_price_voltage_and_switching_response(stem):
    g, bounds, d = load_matpower(CASES / f"pglib_opf_case{stem}.m")
    if g.nb == 14:
        g.c2[g.free_pg_mask] = 100.0
    pt = point(g, bounds, d)
    ots = OtsAnalyzer(g)
    s = ots.second_order_sensitivity(pt, d, bounds)
    np.testing.assert_allclose(s["g_adm"], ots.first_order_sensitivity(pt)["g_adm"], atol=1e-8)
    np.testing.assert_array_equal(s["is_bridge"], ots.bridges())
    ranking = s["ranking"]
    assert np.all(np.diff(s["predicted_delta_cost"][ranking]) >= 0)
    np.testing.assert_array_equal(np.sort(ranking), np.flatnonzero(~s["is_bridge"]))

    h = 2.e-5
    i = np.argmax(abs(s["d_lmp_d_p"]))
    j = np.argmax(abs(s["d_vm_d_q"]))
    # Exercise an active MVA constraint on the 118-bus network.
    if g.nb == 118:
        assert s["active_thermal"] == 2
        e = np.flatnonzero(g.has_rate_mask)[np.argmax(pt.lam_g[2*g.nb:].reshape(2, -1).max(axis=0))]
    else:
        e = np.argmax(abs(s["curvature"]))

    def solve_at(t):
        dp, dq, scaled = d.copy(), d.copy(), g.copy()
        dp[i] += t
        dq[g.nb+j] += t
        lp = -g.cost_scale * point(g, bounds, dp).lam_g[i]
        vm = point(g, bounds, dq).x[j]
        for field in ("Gff", "Bff", "Gft", "Bft", "Gtt", "Btt", "Gtf", "Btf"):
            getattr(scaled, field)[e] *= 1 + t
        other = point(scaled, bounds, d)
        slope = OtsAnalyzer(scaled).first_order_sensitivity(other)["g_adm"][e] / (1 + t)
        return np.array([lp, vm, slope])

    diff = (solve_at(h) - solve_at(-h)) / (2*h)
    expected = [s["d_lmp_d_p"][i], s["d_vm_d_q"][j], s["curvature"][e]]
    np.testing.assert_allclose(diff, expected, rtol=2e-5, atol=1e-6)


@pytest.mark.skipif(not ENABLED, reason="optional native-hsl backend")
def test_reactive_sharing_is_local():
    g, bounds, d = load_matpower(CASES / "pglib_opf_case1888_rte.m")
    pt = point(g, bounds, d, tol=1e-8)
    s = OtsAnalyzer(g).second_order_sensitivity(pt, d, bounds)
    assert np.isfinite(s["d_lmp_d_p"]).all()
    assert np.isfinite(s["curvature"]).all()
    ambiguous = np.flatnonzero(np.isnan(s["d_vm_d_q"]))
    assert len(ambiguous) == 44
    assert np.all(np.isin(ambiguous, g.gen_bus_idx))
    for bus in ambiguous:
        incident = (g.f_idx == bus) | (g.t_idx == bus)
        assert np.sum(incident) == 1 and g.r_pu[incident][0] == 0.
