"""Exercise physical cut inequalities independently of OPF convergence."""

from types import SimpleNamespace

import numpy as np
import pytest
from native_grid.iidm import _Branches
from native_grid.iidm_diagnostics import bridge_flow_conflicts, screen_branch_outages


def network(edges):
    fr, to = np.asarray(edges).T
    n, m = max(max(fr), max(to)) + 1, len(fr)
    grid = SimpleNamespace(
        nb=n,
        ng=1,
        gen_bus_idx=np.array([0]),
        base_mva=100.0,
        pg_min=np.array([-50.0]),
        pg_max=np.array([50.0]),
        qg_min=np.array([-50.0]),
        qg_max=np.array([50.0]),
        vm_min=np.full(n, 0.9),
        vm_max=np.full(n, 1.1),
        gs_pu=np.zeros(n),
        bs_pu=np.zeros(n),
    )
    lines = _Branches(
        np.array([f"E{i}" for i in range(m)]),
        fr,
        to,
        np.full(m, 0.1 + 1.5j),
        np.zeros(m, complex),
        np.zeros(m, complex),
        np.ones(m, complex),
        np.zeros((m, 2), complex),
    )
    return SimpleNamespace(
        grid=grid,
        bus_ids=np.arange(n),
        demand=np.zeros(2 * n),
        branches=lines,
        nominal_kv=np.full(n, 100.0),
        current_limit_a=np.full((m, 2), np.inf),
        apparent_limit_mva=np.full((m, 2), np.inf),
    )


@pytest.mark.parametrize("orientation", [0, 1])
@pytest.mark.parametrize("sign", [-1, 1])
def test_directed_import_or_export_uses_physical_current_at_maximum_voltage(orientation, sign):
    case = network([(1, 0) if orientation == 0 else (0, 1)])
    case.demand[1] = sign * 0.96
    # The conservative dispatch cap at minimum voltage is only 81.82 MVA.
    amp = 1000 / (np.sqrt(3) * 110.0)
    case.current_limit_a[0, orientation] = 100 * amp
    assert not bridge_flow_conflicts(case)
    case.current_limit_a[0, orientation] = 92 * amp
    (conflict,) = bridge_flow_conflicts(case)
    assert conflict["side"] == orientation + 1 and conflict["bus"] == "1"
    assert conflict["capacity_mva_upper_bound"] == pytest.approx(92.0)
    allowance = case.grid.base_mva * 1.0e-5
    assert conflict["required_mva_lower_bound"] == pytest.approx(96.0 - allowance, abs=1.0e-8)
    assert conflict["excess_mva_lower_bound"] == pytest.approx(4.0 - allowance, abs=1.0e-8)


def test_complex_power_limits_export_even_with_large_unrated_internal_loss_bound():
    case = network([(0, 1), (1, 2)])
    case.demand[2] = -1.0
    case.apparent_limit_mva[0, 1] = 90.0
    (hit,) = bridge_flow_conflicts(case)
    # P alone can be absorbed by I²R in this relaxation. The associated
    # reactive loss rules this out. A negative Q coefficient separates it.
    assert hit["buses"] == 2 and hit["projection"][1] < 0
    assert 98.0 < hit["required_mva_lower_bound"] <= 100.0
    assert hit["capacity_mva_upper_bound"] == 90.0


def test_parallel_corridors_are_not_single_branch_cuts():
    case = network([(0, 1), (1, 0)])
    case.demand[1] = 1.0
    case.apparent_limit_mva[:] = 60.0
    assert not bridge_flow_conflicts(case)


def test_single_ended_branch_is_accounted_as_shunt_only():
    case = network([(0, 1), (-1, 1)])
    case.apparent_limit_mva[:] = 80.0
    case.demand[1] = 0.90
    case.grid.bs_pu[1] = -0.45
    (hit,) = bridge_flow_conflicts(case)
    assert hit["branch"] == "E0" and hit["required_mva_lower_bound"] > 96.0


def test_feasible_witnesses_with_tapped_signed_lines_and_shunts_are_never_cut_off():
    rng = np.random.default_rng(20261230)
    for trial in range(32):
        case = network([(1, 0), (2, 1), (3, 1), (3, 4), (5, 4), (3, 5), (5, 6)])
        b, g = case.branches, case.grid
        b.z[:] = rng.uniform(0.01, 2.0, len(b.fr)) + 1j * rng.uniform(1.0, 9.0, len(b.fr))
        b.z[1] = -0.2 - 4.0j
        b.ratio[:] = rng.uniform(0.75, 1.3, len(b.fr)) * np.exp(1j * rng.uniform(-0.3, 0.3, len(b.fr)))
        b.y1[:] = rng.uniform(-0.003, 0.003, len(b.fr)) + 0.01j
        b.y2[:] = rng.uniform(-0.002, 0.002, len(b.fr)) - 0.005j
        g.gs_pu[:] = rng.uniform(-0.1, 0.1, g.nb)
        g.bs_pu[:] = rng.uniform(-0.4, 0.4, g.nb)
        vm = rng.uniform(0.96, 1.04, g.nb)
        if trial % 2:
            case.nominal_kv[:] = rng.uniform(13.8, 400.0, g.nb)
            g.gen_bus_idx = np.array([0, 0, 2])
            g.ng = 3
            g.pg_min, g.pg_max = -rng.random(3), rng.random(3)
            g.qg_min, g.qg_max = -rng.random(3), rng.random(3)
        else:
            g.vm_min[:] = g.vm_max[:] = vm
        voltage = case.nominal_kv * vm * np.exp(1j * rng.uniform(-0.1, 0.1, g.nb))
        terminal = b.flows(voltage)
        # Tight ratings at both ends, with the appropriate tap orientation.
        case.current_limit_a[:] = (
            1000 * np.abs(terminal) / (np.sqrt(3) * np.abs(voltage[np.column_stack((b.fr, b.to))]))
        )
        case.apparent_limit_mva[:] = np.abs(terminal)
        case.apparent_limit_mva[::2, 0] = np.inf
        case.current_limit_a[1::2, 1] = np.inf
        power = -(g.gs_pu - 1j * g.bs_pu) * vm**2
        np.add.at(power, b.fr, -terminal[:, 0] / g.base_mva)
        np.add.at(power, b.to, -terminal[:, 1] / g.base_mva)
        case.demand = np.r_[power.real, power.imag]
        assert not bridge_flow_conflicts(case)
        j = trial % len(b.fr)
        power[b.fr[j]] += terminal[j, 0] / g.base_mva
        power[b.to[j]] += terminal[j, 1] / g.base_mva
        case.demand = np.r_[power.real, power.imag]
        assert not any(h["outage"] == b.ids[j] for h in screen_branch_outages(case)["conflicts"])


@pytest.mark.parametrize("open_position", [(-1, 1), (1, -1)])
def test_inactive_end_before_transformer_does_not_shift_ratings(open_position):
    case = network([open_position, (1, 0)])
    case.nominal_kv[:] = [400.0, 100.0]
    case.branches.ratio[:] = [1.2, 4 * np.exp(0.13j)]
    case.current_limit_a[0, :] = 2.0
    case.current_limit_a[1, 0] = 500.0
    case.demand[1] = 1.10
    (hit,) = bridge_flow_conflicts(case)
    assert hit["branch"] == "E1" and hit["side"] == 1
    assert hit["capacity_mva_upper_bound"] == pytest.approx(np.sqrt(3.0) * 110 * 0.5)
    assert screen_branch_outages(case)["islanding"] == ["E1"]


def test_two_parallel_lines_leave_one_overloaded_bridge_but_three_do_not():
    case = network([(0, 1), (1, 0)])
    case.demand[1] = 1.0
    case.apparent_limit_mva[:] = 60.0
    s = screen_branch_outages(case)
    assert not s["islanding"] and s["unresolved"] == 0
    assert [(h["outage"], h["branch"], h["side"]) for h in s["conflicts"]] == [
        ("E0", "E1", 1),
        ("E1", "E0", 2),
    ]
    triple = network([(0, 1), (1, 0), (0, 1)])
    triple.demand[1] = 1.0
    triple.apparent_limit_mva[:] = 60.0
    assert screen_branch_outages(triple) == {
        "closed_branches": 3,
        "islanding": [],
        "conflicts": [],
        "unresolved": 3,
    }


def test_removing_bridge_overloads_another_even_when_both_islands_can_balance():
    case = network([(0, 1), (1, 2)])
    case.demand[1] = 2.0
    g = case.grid
    g.gen_bus_idx = np.array([0, 2])
    g.ng = 2
    g.pg_min = np.zeros(2)
    g.pg_max = np.full(2, 3.0)
    g.qg_min = np.full(2, -0.5)
    g.qg_max = np.full(2, 0.5)
    case.apparent_limit_mva[:] = [[100.0, 100.0], [250.0, 250.0]]
    assert not bridge_flow_conflicts(case)
    s = screen_branch_outages(case)
    assert s["islanding"] == ["E0", "E1"] and s["unresolved"] == 1
    (hit,) = s["conflicts"]
    assert hit["outage"] == "E1" and hit["branch"] == "E0" and hit["buses"] == 1
    assert hit["kind"] == "transfer" and hit["excess_mva_lower_bound"] > 99.0


def test_full_device_outage_changes_internal_shunt_losses_in_either_direction():
    case = network([(0, 1), (1, 2), (2, 1)])
    case.apparent_limit_mva[0, 1] = 120.0
    case.branches.y1[1] = 0.006
    case.demand[1] = -1.50
    assert not bridge_flow_conflicts(case)
    bad = screen_branch_outages(case)["conflicts"]
    assert any(h["outage"] == "E1" and h.get("branch") == "E0" for h in bad)
    assert all(h["outage"] != "E2" for h in bad)
    case.branches.y1[1] = -0.006
    case.demand[1] = -1.0
    assert bridge_flow_conflicts(case)
    bad = screen_branch_outages(case)["conflicts"]
    assert all(h["outage"] != "E1" for h in bad)
    assert any(h["outage"] == "E2" and h.get("branch") == "E0" for h in bad)


@pytest.mark.parametrize("reactance", [1.0e-160, 1.0e-308])
def test_unrated_remote_near_short_does_not_blind_small_pocket(reactance):
    case = network([(0, 1), (0, 2)])
    case.nominal_kv[:] = 10.0
    case.branches.z[1] = reactance * 1j
    case.demand[1] = 1.2
    case.apparent_limit_mva[0, 1] = 80.0
    with np.errstate(over="raise", invalid="raise"):
        (hit,) = bridge_flow_conflicts(case)
        assert hit["excess_mva_lower_bound"] > 39.99
        screen = screen_branch_outages(case)
    assert len(screen["conflicts"]) == 2 and all(r["buses"] == 1 for r in screen["conflicts"])


@pytest.mark.parametrize("axis", ["pg", "qg"])
def test_wide_generator_box_does_not_hide_unrelated_overload(axis):
    case = network([(0, 1), (0, 2)])
    case.demand[1] = 1.2
    case.apparent_limit_mva[0, 1] = 80.0
    getattr(case.grid, axis + "_min")[:] = -1.0e20
    getattr(case.grid, axis + "_max")[:] = 1.0e20
    (hit,) = bridge_flow_conflicts(case)
    assert hit["required_mva_lower_bound"] == pytest.approx(119.999, abs=1.0e-8)
    screen = screen_branch_outages(case)
    assert {r["outage"] for r in screen["conflicts"]} == {"E0", "E1"}
    for row in screen["conflicts"]:
        assert row["required_mva_lower_bound"] == pytest.approx(119.999, abs=1.0e-8)


def test_one_sided_wide_box_keeps_the_binding_minimum():
    case = network([(0, 1)])
    case.grid.pg_min[:] = 1.20
    case.grid.pg_max[:] = 1.0e20
    case.apparent_limit_mva[0, 0] = 80.0
    (hit,) = bridge_flow_conflicts(case)
    assert hit["required_mva_lower_bound"] == pytest.approx(119.999, abs=1.0e-8)


@pytest.mark.parametrize("quantity", ["p", "q"])
def test_unbounded_orthogonal_range_at_same_bus_is_ignored(quantity):
    case = network([(0, 1)])
    case.grid.gen_bus_idx[:] = 1
    axis = 0 if quantity == "p" else 1
    for i, attr in enumerate(("pg", "qg")):
        width = 0.0 if axis == i else 1.0e20
        getattr(case.grid, attr + "_min")[:] = -width
        getattr(case.grid, attr + "_max")[:] = width
    case.demand[1 + case.grid.nb * axis] = 1.20
    case.apparent_limit_mva[0, 1] = 80.0
    (hit,) = bridge_flow_conflicts(case)
    assert hit["required_mva_lower_bound"] == pytest.approx(119.999, abs=1.0e-8)


def test_dynamic_load_screen_uses_the_minimum_viable_consumption():
    from native_grid.iidm_devices import IidmStudy, VoltageLoad

    case = network([(0, 1)])
    case.demand[1] = 1.2
    case.apparent_limit_mva[0, 1] = 100.0
    load = VoltageLoad("motor", 1, 120.0 + 0j, np.array([[120.0], [0.0]]), np.ones((2, 1)))
    study = IidmStudy(case, {}, [load])
    assert bridge_flow_conflicts(case)
    assert not bridge_flow_conflicts(study)
    case.apparent_limit_mva[0, 1] = 95.0
    (hit,) = bridge_flow_conflicts(study)
    assert hit["required_mva_lower_bound"] == pytest.approx(0.9**2 * 120.0 - 0.001, abs=1.0e-8)


def test_two_terminals_and_outage_balance_are_separate_constraints():
    case = network([(1, 0)])
    case.grid.pg_min[:] = case.grid.pg_max[:] = 1.0
    case.demand[1] = 1.0
    case.apparent_limit_mva[:] = [60.0, 70.0]
    assert {h["side"] for h in bridge_flow_conflicts(case)} == {1, 2}
    result = screen_branch_outages(case)
    assert result["islanding"] == ["E0"]
    (hit,) = result["conflicts"]
    assert hit["kind"] == "balance" and hit["capacity_mva_upper_bound"] == 0.0 and hit["buses"] == 1
