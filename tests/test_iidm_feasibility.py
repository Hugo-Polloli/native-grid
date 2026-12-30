# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Physical replay of branch-flow separation witnesses."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from native_grid.iidm_devices import read_iidm_study
from native_grid.iidm_diagnostics import bridge_flow_conflicts
from native_grid.iidm_feasibility import branch_flow_conflict, verify_branch_flow_conflict

pp = pytest.importorskip("pypowsybl")

BANDS = {"voltage_band_pu": (0.8, 1.2), "reactive_band_mvar": (-5e3, 5e3)}


def two_feeders(path, rating="ACTIVE_POWER"):
    # Keep both feeders. There is no single bridge into the load pocket.
    network = pp.network.create_ieee14()
    network.update_loads(id="B14-L", p0=50.0, q0=0.0)
    for line in ("L9-14-1", "L13-14-1"):
        network.create_loading_limits(
            element_id=line, side="TWO", name="permanent", type=rating, value=10.0, acceptable_duration=-1
        )
    network.save(str(path), format="XIIDM")
    return read_iidm_study(path, **BANDS)


def test_replay_needs_no_solver_and_rejects_stale_or_invalid_weights(tmp_path):
    study = two_feeders(tmp_path / "feeder.xiidm")
    c = study.nominal
    assert not bridge_flow_conflicts(study)
    # Node 14 needs 50 MW. The two terminal inflows can supply at most 20.
    node = c.bus_ids[c.branches.to[list(c.branches.ids).index("L9-14-1")]]
    witness = {
        "buses": {str(node): [-1.0, 0.0]},
        "branches": {"L9-14-1": [0.0, 0.0, 0.0, 0.0, 1.0], "L13-14-1": [0.0, 0.0, 0.0, 0.0, 1.0]},
    }
    bound = verify_branch_flow_conflict(study, witness)
    assert 29.99 < bound["nodal_mismatch_lower_bound_mva"] <= 30.0
    relieved = replace(study, nominal=replace(c, active_limit_mw=4 * c.active_limit_mw))
    assert verify_branch_flow_conflict(relieved, witness) is None
    tampered = deepcopy(witness)
    tampered["buses"][str(node)][0] = 0.0
    assert verify_branch_flow_conflict(study, tampered) is None
    for bad in (True, np.nan, np.inf, 1.0e90, "1"):
        broken = deepcopy(witness)
        broken["branches"]["L9-14-1"][2] = bad
        with pytest.raises(ValueError, match="invalid"):
            verify_branch_flow_conflict(study, broken)
    with pytest.raises(ValueError, match="unknown"):
        verify_branch_flow_conflict(study, dict(witness, buses={"nonexistent": [1.0, 0.0]}))


@pytest.mark.parametrize("rating", ["ACTIVE_POWER", "CURRENT", "APPARENT_POWER"])
def test_failed_solver_gets_a_replayable_bound_on_a_mesh(tmp_path, rating):
    pytest.importorskip("highspy")
    study = two_feeders(tmp_path / "limited.xiidm", rating)
    proof = branch_flow_conflict(study)
    assert proof and proof["weighted_gap_pu"] > 0
    check = verify_branch_flow_conflict(study, json.loads(json.dumps(proof["weights"])))
    assert check == {k: v for k, v in proof.items() if k != "weights"}
    assert check["nodal_mismatch_lower_bound_mva"] > 0.001


def test_checker_never_promotes_a_failed_dispatch(tmp_path, capsys):
    pytest.importorskip("highspy")
    from native_grid.__main__ import main

    path = tmp_path / "limited.xiidm"
    study = two_feeders(path)
    out = tmp_path / "out.json"
    assert (
        main(
            [
                "--formulation",
                "iidm",
                "--explain-failure",
                "--voltage-band-pu",
                "0.8",
                "1.2",
                "--reactive-band-mvar",
                "-5000",
                "5000",
                "--solution",
                str(out),
                str(path),
            ]
        )
        == 1
    )
    row = json.loads(capsys.readouterr().out)
    assert row["stage"] == "failed" and not row["ok"] and not out.exists()
    assert verify_branch_flow_conflict(study, row["branch_flow_conflict"]["weights"])["weighted_gap_pu"] > 0


def exact_pi(*, phase=0.1, loop=False, ratio=1.05):
    # Construct an exactly balanced point in kV, ohms and siemens.
    # Both orientations are at their current and active power limits.
    from types import SimpleNamespace

    from native_grid.iidm_devices import IidmStudy

    n = 1 if loop else 2
    z = 121.0 * complex(0.02, -0.11)
    y1 = complex(0.01, 0.18) / 121
    y2 = complex(-0.002, -0.04) / 121
    tap = ratio * np.exp(1j * phase)
    v = np.array([0.98 * 110.0, 1.04 * 110.0 * np.exp(1j * (phase + 0.03))][:n])
    f, t = v[0] * tap, v[-1]
    flow = np.array([f * np.conj((f - t) / z + y1 * f), t * np.conj((t - f) / z + y2 * t)])
    amps = abs(flow) * 1000 / (np.sqrt(3) * abs(v[[0, -1]]))
    consumption = -flow if not loop else np.array([-flow.sum()])
    b = SimpleNamespace(
        ids=np.array(["branch"]),
        fr=np.array([0]),
        to=np.array([n - 1]),
        ratio=np.array([tap]),
        z=np.array([z]),
        y1=np.array([y1]),
        y2=np.array([y2]),
    )
    g = SimpleNamespace(
        nb=n,
        ne=1,
        base_mva=100.0,
        gs_pu=np.zeros(n),
        bs_pu=np.zeros(n),
        vm_min=abs(v) / 110.0,
        vm_max=abs(v) / 110.0,
        gen_bus_idx=np.array([], dtype=int),
        pg_min=np.array([]),
        pg_max=np.array([]),
        qg_min=np.array([]),
        qg_max=np.array([]),
    )
    c = SimpleNamespace(
        grid=g,
        branches=b,
        bus_ids=np.array(["left", "right"][:n]),
        nominal_kv=np.full(n, 110.0),
        demand=np.r_[consumption.real, consumption.imag] / 100.0,
        current_limit_a=amps[None, :],
        apparent_limit_mva=abs(flow)[None, :],
        active_limit_mw=abs(flow.real)[None, :],
    )
    return IidmStudy(c, {}, [])


@pytest.mark.parametrize(
    "phase,loop", [(0.25, False), (-0.2, False), (np.pi, False), (0.0, True), (-0.08, True)]
)
def test_oriented_tap_and_self_loop_duals_on_tight_known_points(phase, loop):
    pytest.importorskip("highspy")
    study = exact_pi(phase=phase, loop=loop, ratio=1.0 if loop and phase == 0 else 1.05)
    assert branch_flow_conflict(study) is None
    rng = np.random.default_rng(515)
    for _ in range(50):
        weights = {
            "buses": {str(i): rng.normal(size=2).tolist() for i in study.nominal.bus_ids},
            "branches": {"branch": rng.normal(size=5).tolist()},
        }
        assert verify_branch_flow_conflict(study, weights) is None
    # Keep both ends fixed at the original MW loads but cut the
    # active rating. A line with both terminals on one bus counts twice.
    study.nominal.active_limit_mw *= 0.01
    if loop:
        study.nominal.demand[0] += 10.0
    proof = branch_flow_conflict(study)
    assert proof and verify_branch_flow_conflict(study, proof["weights"])


def test_voltage_only_obstruction_produces_a_ray_without_nodal_weights():
    pytest.importorskip("highspy")
    study = exact_pi(loop=True, ratio=2.0)
    study.nominal.current_limit_a[:] = 0.01
    result = branch_flow_conflict(study)
    assert result and result["weights"]["branches"]
    assert "nodal_mismatch_lower_bound_mva" not in result
    assert verify_branch_flow_conflict(study, result["weights"])["weighted_gap_pu"] > 0.0


def test_voltage_only_obstruction_and_unrated_terminals():
    study = exact_pi(loop=True, ratio=2.0)
    c = study.nominal
    c.current_limit_a[:] = 0.01
    weights = {"buses": {}, "branches": {"branch": [-1.0, 0.0, 0.0, 0.0, 0.0]}}
    checked = verify_branch_flow_conflict(study, weights)
    assert checked["weighted_gap_pu"] > 1.0 and "nodal_mismatch_lower_bound_mva" not in checked
    weights["buses"] = {"left": [1.0e-310, 0.0]}
    assert verify_branch_flow_conflict(study, weights) is None
    c.current_limit_a[:] = c.apparent_limit_mva[:] = c.active_limit_mw[:] = np.inf
    for row in ([0.0, -1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]):
        assert verify_branch_flow_conflict(study, {"buses": {}, "branches": {"branch": row}}) is None
    c.branches.to[0] = -1
    for malformed in (
        weights,
        {},
        dict(extra=1, **weights),
        {"buses": None, "branches": {}},
        {"buses": {}, "branches": 1},
        {"buses": {"left": [1.0]}, "branches": {}},
    ):
        with pytest.raises(ValueError):
            verify_branch_flow_conflict(study, malformed)


def test_signed_load_envelopes_and_extreme_exponents():
    pytest.importorskip("highspy")
    from native_grid.iidm_devices import VoltageLoad

    study = exact_pi()
    c = study.nominal
    load = VoltageLoad(
        "signed",
        1,
        -30.0 + 15.0j,
        np.array([[-36.0, -6.0, 12.0], [15.0, 0.0, 0.0]]),
        np.array([[0.0, 0.5, 1.0], [1.35, 0.0, 0.0]]),
    )
    study.loads.append(load)
    actual, _ = load.value_and_slope(c.grid.vm_min[1] ** 2)
    diff = (load.nominal - actual) / c.grid.base_mva
    c.demand[[1, 3]] += [diff.real, diff.imag]
    assert branch_flow_conflict(study) is None
    weights = {"buses": {"right": [1.0, 1.0]}, "branches": {}}
    assert verify_branch_flow_conflict(study, weights) is None
    load.powers[1, 0] = 1.0e8
    assert verify_branch_flow_conflict(study, weights) is None
    assert branch_flow_conflict(study) is None


def test_controls_and_converter_schedules_use_imported_injection_bounds(tmp_path):
    pytest.importorskip("highspy")
    network = pp.network.create_four_substations_node_breaker_network()
    for switch in network.get_static_var_compensators(attributes=[]).index:
        network.update_static_var_compensators(id=switch, p=0.0, q=0.0)
    path = tmp_path / "converter.xiidm"
    network.save(str(path), format="XIIDM")
    for component in (0, 1):
        study = read_iidm_study(path, synchronous_component=component, hvdc_setpoints=True, **BANDS)
        c = study.nominal
        assert c.assumptions["curve_boxes"] > 0
        assert c.assumptions["voltage_regulating_vscs"] or c.assumptions["voltage_regulating_svcs"]
        assert study.solve()["ok"] and branch_flow_conflict(study) is None
        study = replace(study, nominal=replace(c, demand=c.demand.copy()))
        study.nominal.demand[0] += 1000.0
        assert branch_flow_conflict(study)["weighted_gap_pu"] > 0


def test_no_false_certificate_with_voltage_curves_and_open_shunt(tmp_path):
    pytest.importorskip("highspy")
    n = pp.network.create_ieee14()
    n.update_lines(id="L9-14-1", connected2=False)
    xml = n.save_to_string("XIIDM")
    i = xml.index("/>", xml.index("<iidm:load "))
    z = '<iidm:zipModel c0p="0.5" c1p="0.2" c2p="0.3" c0q="0.1" c1q="0.5" c2q="0.4"/>'
    path = tmp_path / "curves.xiidm"
    path.write_text(xml[:i] + ">" + z + "</iidm:load>" + xml[i + 2 :], encoding="utf-8")
    study = read_iidm_study(path, **BANDS)
    assert study.loads and study.solve()["ok"]
    assert branch_flow_conflict(study) is None
    assert branch_flow_conflict(study, max_buses=2) is None
    rng = np.random.default_rng(42)
    b = study.nominal.branches
    for _ in range(12):
        witness = {
            "buses": {str(i): rng.normal(size=2).tolist() for i in study.nominal.bus_ids},
            "branches": {
                str(k): [rng.normal(), rng.random(), rng.random(), 0.0, 0.0]
                for k in b.ids[(b.fr >= 0) & (b.to >= 0)]
            },
        }
        assert verify_branch_flow_conflict(study, witness) is None
    for bad in (True, 0, -1):
        with pytest.raises(ValueError, match="max_buses"):
            branch_flow_conflict(study, max_buses=bad)
    for bad in (True, 0.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="time_limit"):
            branch_flow_conflict(study, time_limit_s=bad)
