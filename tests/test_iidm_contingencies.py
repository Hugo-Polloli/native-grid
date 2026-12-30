# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Offline, whole-branch contingency studies on physically distinct bus sections."""

import hashlib

import numpy as np
import pytest
from native_grid.iidm import read_iidm
from native_grid.iidm_contingencies import _require_same_equipment, study_couplers

pp = pytest.importorskip("pypowsybl")

BANDS = {"voltage_band_pu": (0.8, 1.2), "reactive_band_mvar": (-5_000.0, 5_000.0)}


def feeder(n, label, endpoint, limit=None):
    n.create_lines(
        id=label,
        voltage_level1_id="VL13",
        voltage_level2_id="VL14",
        bus1_id="B13",
        bus2_id=endpoint,
        r=0.01,
        x=0.1,
        g1=0.0,
        b1=0.0,
        g2=0.0,
        b2=0.0,
    )
    if limit is not None:
        rate(n, label, limit)


def rate(n, label, mva):
    n.create_loading_limits(
        element_id=label,
        side="TWO",
        name="permanent",
        type="APPARENT_POWER",
        value=mva,
        acceptable_duration=-1,
    )


def split_bus(path, limit=None, *, parallel=False, west=False, initially_overloaded=False, scarce=False):
    n = pp.network.create_ieee14()
    n.create_buses(id="annex", voltage_level_id="VL14")
    n.create_switches(
        id="coupler", voltage_level_id="VL14", bus1_id="B14", bus2_id="annex", kind="BREAKER", open=True
    )
    n.create_loads(id="demand", voltage_level_id="VL14", bus_id="annex", p0=3.0, q0=0.5)
    feeder(n, "feeder", "annex", limit)
    if parallel:
        feeder(n, "second", "annex", limit)
    if west:
        n.create_buses(id="west", voltage_level_id="VL14")
        n.create_switches(
            id="alternative",
            voltage_level_id="VL14",
            bus1_id="B14",
            bus2_id="west",
            kind="BREAKER",
            open=True,
        )
        n.create_loads(id="demand2", voltage_level_id="VL14", bus_id="west", p0=1.0, q0=0.25)
        feeder(n, "west-feeder", "west", 0.8 if initially_overloaded else None)
    if scarce:
        rate(n, "L9-14-1", 18.0)
        rate(n, "L13-14-1", 12.0)
    n.save(str(path), format="XIIDM")


@pytest.mark.parametrize("initially_overloaded", [True, False])
@pytest.mark.parametrize("terminal", [True, False])
def test_priority_by_crossed_cuts_and_chaining_from_initial_recovery(
    tmp_path, initially_overloaded, terminal
):
    path = tmp_path / "multi.xiidm"
    split_bus(path, 1.8, parallel=True, west=True, initially_overloaded=initially_overloaded)
    study = study_couplers(path, max_closures=2, terminal_limits=terminal, **BANDS)
    assert study.solution["ok"]
    if initially_overloaded:
        assert not study.initial.original["ok"]
        assert study.initial.diagnostic is not None and not study.initial.diagnostic["ok"]
        assert (study.initial.best_trial.case.terminal_limits is not None) == terminal
        assert study.initial.best_trial.breaker_id == "alternative"
        assert len(study.trials) == 1
    else:
        assert study.initial.original["ok"]
        assert [x.breaker_id for x in study.trials] == ["coupler", "alternative"]
        assert study.trials[1].removed_conflicts == ["west-feeder"]
    assert study.trials[0].removed_conflicts == ["feeder", "second"]
    transfers = {x["outage"] for x in study.initial_screen["conflicts"] if x["kind"] == "transfer"}
    assert transfers == {"feeder", "second"} and transfers <= set(study.recovered)


def test_removing_a_warning_does_not_count_a_failed_ac_trial(tmp_path):
    path = tmp_path / "scarce.xiidm"
    split_bus(path, 1.7, parallel=True, scarce=True)
    study = study_couplers(path, **BANDS)
    assert study.solution["ok"] and "L9-14-1" in study.trials[0].removed_conflicts
    failed = next(row for row in study.checks if row.outage == "L9-14-1")
    assert failed.rejected and not failed.solution["ok"]
    assert "L9-14-1" not in study.recovered
    assert {"feeder", "second"} <= set(study.recovered)


def test_received_current_allows_a_radial_load_above_the_voltage_floor_rating(tmp_path):
    path = tmp_path / "radial.xiidm"
    split_bus(path)
    n = pp.network.load(str(path))
    kv = n.get_voltage_levels().loc["VL14", "nominal_v"]
    # The 3 + j0.5 MVA demand needs Vm >= 1.0138 pu at this limit.
    amps = 3000.0 / (np.sqrt(3.0) * kv)
    n.create_loading_limits(
        element_id="feeder",
        side="TWO",
        name="permanent",
        type="CURRENT",
        value=amps,
        acceptable_duration=-1,
    )
    conservative = read_iidm(n, **BANDS)
    assert not conservative.solve()["ok"]
    case = read_iidm(n, terminal_limits=True, **BANDS)
    solved = case.solve()
    assert solved["ok"] and solved["audit"]["kkt"] <= 1.0e-7
    i = np.flatnonzero(case.branches.ids == "feeder").item()
    out = solved["output"]
    assert out["branch_current_a"][i, 1] <= amps + 1.0e-4
    vm = abs(out["voltage_kv"][case.branches.to[i]]) / kv
    assert vm >= abs(3.0 + 0.5j) / 3.0 - 1.0e-6


def test_terminal_limits_follow_bus_merges_and_checked_outages(tmp_path):
    from native_grid.iidm_devices import read_iidm_study

    path = tmp_path / "terminal.xiidm"
    split_bus(path, limit=70.0)
    network = pp.network.load(str(path))
    network.create_loading_limits(
        element_id="L9-14-1",
        side="ONE",
        name="permanent",
        type="CURRENT",
        value=10000.0,
        acceptable_duration=-1,
    )
    network.save(str(path), format="XIIDM")
    original = path.read_bytes()
    with pytest.raises(ValueError, match="terminal_limits"):
        read_iidm(path, terminal_limits=1, **BANDS)
    with pytest.raises(ValueError, match="boolean"):
        read_iidm_study(path, terminal_limits=1, **BANDS)
    assert read_iidm(path, **BANDS).terminal_limits is None
    study = study_couplers(path, terminal_limits=True, **BANDS)
    nominal = read_iidm_study(path, terminal_limits=True, **BANDS).nominal
    np.testing.assert_array_equal(study.initial.base.terminal_limits, nominal.terminal_limits)
    assert study.solution["ok"] and study.recovered == ["feeder"]
    (post,) = study.checks
    assert post.solution["ok"] and "feeder" not in post.case.branches.ids
    for case in (study.initial.base, study.case, post.case):
        b, g = case.branches, case.grid
        ids = b.ids[(b.fr >= 0) & (b.to >= 0)]
        assert case.terminal_limits.shape == (g.ne, 4)
        one = np.flatnonzero(ids == "L9-14-1").item()
        nominal = case.nominal_kv[b.fr[b.ids == "L9-14-1"]].item()
        assert case.terminal_limits[one] == pytest.approx(
            [0.0, 3 * (nominal * 10 / g.base_mva) ** 2, 0.0, 0.0]
        )
        if "feeder" in ids:
            two = np.flatnonzero(ids == "feeder").item()
            assert case.terminal_limits[two] == pytest.approx([0.0, 0.0, (70 / g.base_mva) ** 2, 0.0])
    assert path.read_bytes() == original


def test_recovery_requires_a_full_ac_outage_trial(tmp_path):
    path = tmp_path / "split.xiidm"
    split_bus(path)
    digest = hashlib.sha256(path.read_bytes()).digest()
    no_action = study_couplers(path, max_closures=0, **BANDS)
    assert not no_action.trials and not no_action.recovered
    assert no_action.solution["ok"] and no_action.initial_screen == no_action.final_screen
    screened = study_couplers(path, max_post_checks=0, **BANDS)
    assert not screened.final_screen["conflicts"]
    assert not screened.checks and not screened.recovered
    study = study_couplers(path, **BANDS)
    assert study.solution["ok"] and study.initial.original["ok"]
    assert study.initial.best_trial is None
    (initial,) = study.initial_screen["conflicts"]
    assert initial["outage"] == "feeder" and initial["kind"] == "balance"
    assert initial["excess_mva_lower_bound"] > 3.0
    (trial,) = study.trials
    assert trial.breaker_id == "coupler" and trial.rejected is None
    assert trial.removed_conflicts == ["feeder"] == study.recovered
    assert set(study.initial_screen["islanding"]) - set(study.final_screen["islanding"]) == {"feeder"}
    (post,) = study.checks
    assert post.solution["ok"] and post.solution["audit"]["kkt"] < 1.0e-7
    assert post.solution["output"]["max_mismatch_mva"] < 1.0e-5
    assert "feeder" in study.case.branches.ids and "feeder" not in post.case.branches.ids
    assert study.case.grid.nb == study.initial.base.grid.nb - 1
    assert sum(post.case.demand[: post.case.grid.nb]) == pytest.approx(
        sum(study.initial.base.demand[: study.initial.base.grid.nb])
    )
    assert hashlib.sha256(path.read_bytes()).digest() == digest
    assert study.input_sha256 == digest.hex()
    original = pp.network.load(str(path))
    assert original.get_switches().loc["coupler", "open"]
    assert original.get_lines().loc["feeder", "connected2"]


def test_redispatch_budget_rejects_an_expensive_but_feasible_closure(tmp_path):
    path = tmp_path / "limited.xiidm"
    split_bus(path, limit=4.0)
    unconstrained = study_couplers(path, **BANDS)
    assert unconstrained.recovered == ["feeder"]
    limited = study_couplers(path, max_extra_redispatch_mw2=0, **BANDS)
    (trial,) = limited.trials
    assert trial.rejected == "intact redispatch budget exceeded"
    assert trial.squared_redispatch_mw2 > limited.solution["output"]["squared_redispatch_mw2"] + 100
    assert limited.initial_screen == limited.final_screen
    assert not limited.recovered and not limited.checks and not trial.removed_conflicts
    for budget in (-1, float("nan"), np.inf, "ten", True):
        with pytest.raises(ValueError, match="redispatch"):
            study_couplers(path, max_extra_redispatch_mw2=budget)


def test_corrective_action_is_bounded_against_the_accepted_intact_dispatch(tmp_path):
    path = tmp_path / "moves.xiidm"
    split_bus(path)
    free = study_couplers(path, **BANDS)
    (post,) = free.checks

    def peak(study):
        return max(
            abs(
                study.solution["output"]["generation_mva"].real
                - study.checks[0].solution["output"]["generation_mva"].real
            )
        )

    assert post.change_limit_mw is None
    assert post.peak_change_mw == pytest.approx(peak(free))
    assert post.peak_change_mw > 0.01
    strict = study_couplers(path, max_corrective_change_mw=0.0, **BANDS)
    assert strict.checks[0].rejected and "MW change" in strict.checks[0].rejected
    assert not strict.recovered
    assert strict.solution["ok"] and strict.final_screen == free.final_screen
    limited = study_couplers(path, max_corrective_change_mw=5.0, corrective_bisections=5, **BANDS)
    (attempt,) = limited.checks
    assert limited.recovered == ["feeder"] and attempt.solution["ok"]
    assert attempt.peak_change_mw == pytest.approx(peak(limited))
    assert peak(limited) <= attempt.change_limit_mw + 1.0e-4 < 5.0
    assert peak(limited) < peak(free)
    np.testing.assert_array_equal(attempt.case.target_mw, limited.case.target_mw)
    g = attempt.case.grid
    center = limited.solution["output"]["generation_mva"].real / g.base_mva
    assert np.all(g.pg_min >= center - attempt.change_limit_mw / g.base_mva - 1.0e-8)
    assert np.all(g.pg_max <= center + attempt.change_limit_mw / g.base_mva + 1.0e-8)
    for bad in (True, np.nan, np.inf, -1.0, "ten"):
        with pytest.raises(ValueError, match="corrective MW"):
            study_couplers(path, max_corrective_change_mw=bad, **BANDS)
    for bad in (True, -1, 1.5):
        with pytest.raises(ValueError, match="limits"):
            study_couplers(path, corrective_bisections=bad, **BANDS)


def test_reject_partial_outage_or_altered_dispatch_model(tmp_path):
    path = tmp_path / "split.xiidm"
    split_bus(path)
    network = pp.network.load(str(path))
    network.update_switches(id="coupler", open=False)
    base = read_iidm(network, **BANDS)
    network.update_lines(id="feeder", connected1=False)
    partial = read_iidm(network, **BANDS)
    with pytest.raises(ValueError, match="equipment roster"):
        _require_same_equipment(base, partial, outage="feeder")
    network.remove_elements("feeder")
    post = read_iidm(network, **BANDS)
    _require_same_equipment(base, post, outage="feeder")
    with pytest.raises(ValueError, match="terminal limit model"):
        _require_same_equipment(base.with_terminal_limits(), post, outage="feeder")
    post.grid.pg_max[0] += 0.1
    with pytest.raises(ValueError, match="electrical quantities"):
        _require_same_equipment(base, post, outage="feeder")
    network.update_loads(id="demand", p0=0.0)
    with pytest.raises(ValueError, match="electrical quantities"):
        _require_same_equipment(base, read_iidm(network, **BANDS), outage="feeder")


def test_surviving_star_leg_is_a_bridge_even_when_missing_from_outage_roster():
    # 0 -- neutral(1) feeds buses 2,3 through the other windings.
    # Losing a line in the 2,4,5 triangle preserves the first winding cut.
    from types import SimpleNamespace

    import pandas as pd
    from native_grid.iidm_contingencies import _candidates

    switches = pd.DataFrame(
        {
            "kind": ["BREAKER"] * 2,
            "open": True,
            "fictitious": False,
            "bus_breaker_bus1_id": ["A", "A"],
            "bus_breaker_bus2_id": ["B", "C"],
        },
        index=["crosses", "same"],
    )
    buses = pd.DataFrame({"bus_id": ["b4", "b0", "b2"]}, index=["A", "B", "C"])
    network = SimpleNamespace(
        get_switches=lambda **kw: switches, get_bus_breaker_view_buses=lambda **kw: buses
    )
    case = SimpleNamespace(
        grid=SimpleNamespace(nb=6),
        bus_ids=np.array([f"b{i}" for i in range(6)]),
        branches=SimpleNamespace(
            fr=np.array([0, 2, 3, 2, 4, 5]),
            to=np.array([1, 1, 1, 4, 5, 2]),
            ids=np.array(["T:leg:1", "T:leg:2", "T:leg:3", "lost", "L45", "L52"]),
        ),
    )
    row = {
        "kind": "transfer",
        "bus": "b0",
        "outage": "lost",
        "branch": "T:leg:1",
        "excess_mva_lower_bound": 9.0,
    }
    screen = {"islanding": [], "conflicts": [row]}
    assert _candidates(network, case, screen, set()) == [("crosses", (4, 0))]


@pytest.mark.parametrize("unsupported", ["T:leg:1", "paired_boundary"])
def test_unmapped_radial_branch_has_no_inferred_breaker(unsupported):
    from types import SimpleNamespace

    from native_grid.iidm import _switch_candidates

    network = pp.network.create_four_substations_node_breaker_network()
    case = SimpleNamespace(
        grid=SimpleNamespace(nb=2),
        bus_ids=np.array(["leaf", "other"]),
        demand=np.zeros(4),
        radial_voltage_conflicts=lambda: [{"leaf": "leaf"}],
        branches=SimpleNamespace(fr=np.array([0]), to=np.array([1]), ids=np.array([unsupported])),
    )
    assert list(_switch_candidates(network, case, {"diagnostic_ok": False})) == []


def test_no_candidate_or_no_strict_initial_dispatch(tmp_path):
    n = pp.network.create_ieee14()
    path = tmp_path / "original.xiidm"
    n.save(str(path), format="XIIDM")
    study = study_couplers(path, **BANDS)
    assert study.initial.original["ok"] and not study.trials and not study.checks
    assert study.solution is study.initial.original
    n.update_loads(id="B14-L", p0=3000.0, q0=3500.0)
    impossible = tmp_path / "impossible.xiidm"
    n.save(str(impossible), format="XIIDM")
    failed = study_couplers(impossible, recovery_trials=0, **BANDS)
    assert not failed.initial.original["ok"]
    assert failed.initial_screen is None and failed.solution is None and not failed.recovered
    for extra in ({"max_trials": -1}, {"max_post_checks": True}, {"max_closures": np.inf}):
        with pytest.raises(ValueError, match="offline"):
            study_couplers(path, **extra)
    with pytest.raises(ValueError, match="offline"):
        study_couplers(n)
