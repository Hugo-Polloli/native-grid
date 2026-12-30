# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Independent checks for transformer stars, nonlinear loads and declared exchanges."""

import hashlib
import json

import numpy as np
import pytest
from native_grid.iidm_devices import read_iidm_study
from native_grid.iidm_diagnostics import screen_branch_outages

pp = pytest.importorskip("pypowsybl")

BANDS = {"voltage_band_pu": (0.8, 1.2), "reactive_band_mvar": (-5e3, 5e3)}


def add_transformer(n):
    n.create_3_windings_transformers(
        id="T",
        rated_u0=135.0,
        voltage_level1_id="VL4",
        bus1_id="B4",
        voltage_level2_id="VL7",
        bus2_id="B7",
        voltage_level3_id="VL9",
        bus3_id="B9",
        r1=0.25,
        x1=25.0,
        g1=1e-6,
        b1=-4e-6,
        rated_u1=135.0,
        rated_s1=100.0,
        r2=0.1,
        x2=-0.75,
        g2=2e-6,
        b2=0.0,
        rated_u2=14.0,
        rated_s2=100.0,
        r3=0.2,
        x3=21.0,
        g3=0.0,
        b3=5.0e-6,
        rated_u3=12.0,
        rated_s3=100.0,
    )
    for side, t, v in (("TWO", "APPARENT_POWER", 120.0), ("THREE", "CURRENT", 6700.0)):
        n.create_loading_limits(
            element_id="T", side=side, name="permanent", type=t, value=v, acceptable_duration=-1
        )


def test_three_winding_star_matches_independent_native_split(tmp_path):
    n = pp.network.create_ieee14()
    add_transformer(n)
    path = tmp_path / "three.xiidm"
    n.save(str(path), format="XIIDM")
    before = hashlib.sha256(path.read_bytes()).digest()
    study = read_iidm_study(path, **BANDS)
    c = study.nominal
    assert "T" in n.get_3_windings_transformers().index
    assert before == hashlib.sha256(path.read_bytes()).digest()
    assert c.grid.nb == 15 and c.assumptions["omitted_buses"] == 0
    assert len(study.windings["T"]) == 3
    screen = screen_branch_outages(study)
    assert screen["closed_branches"] == 20
    assert screen["excluded_three_winding_transformers"] == ["T"]
    assert not set(study.windings["T"]) & {r["outage"] for r in screen["conflicts"]}
    assert not set(study.windings["T"]) & set(screen["islanding"])
    result = study.solve()
    assert result["ok"] and result["audit"]["kkt"] < 1.0e-7
    V = result["output"]["voltage_kv"]
    flow = result["output"]["branch_mva"]
    pp.network.replace_3_windings_transformers_with_3_2_windings_transformers(n)
    pairs = n.get_2_windings_transformers(all_attributes=True)
    total = 0j
    numerator = 0j
    for i, leg in enumerate(study.windings["T"], 1):
        row = pairs.loc["T-Leg" + str(i)]
        j = list(c.branches.ids).index(leg)
        assert c.bus_ids[c.branches.fr[j]] == row.bus1_id
        assert c.branches.to[j] == 14
        z = complex(row.r_at_current_tap, row.x_at_current_tap)
        y = complex(row.g_at_current_tap, row.b_at_current_tap)
        a = row.rho * np.exp(1j * np.deg2rad(row.alpha))
        if i == 1:
            assert y == pytest.approx(1.0e-6 - 4.0e-6j)
        if i == 2:
            assert z.imag < 0 and c.apparent_limit_mva[j, 0] == 120.0
        if i == 3:
            assert a == pytest.approx(135.0 / 12.0) and c.current_limit_a[j, 0] == 6700.0
        Y = np.array([[abs(a) ** 2 * (1 / z + y), -a.conjugate() / z], [-a / z, 1 / z]])
        v = V[[c.branches.fr[j], 14]]
        np.testing.assert_allclose(flow[j], v * np.conj(Y @ v), atol=1.0e-8)
        total += 1 / z
        numerator += v[0] * a / z
    assert abs(V[14] - numerator / total) < 1.0e-7


def test_star_with_compensated_leg_replays_a_power_conflict(tmp_path):
    pytest.importorskip("highspy")
    from dataclasses import replace

    from native_grid.iidm_feasibility import (
        branch_flow_conflict,
        verify_branch_flow_conflict,
    )

    n = pp.network.create_ieee14()
    add_transformer(n)
    path = tmp_path / "three.xiidm"
    n.save(str(path), format="XIIDM")
    study = read_iidm_study(path, **BANDS)
    assert study.windings and min(study.nominal.branches.z.imag) < 0.0
    assert study.solve()["ok"] and branch_flow_conflict(study) is None
    c = study.nominal
    demand = c.demand.copy()
    j = list(c.branches.ids).index(study.windings["T"][1])
    demand[c.branches.fr[j]] += 100.0
    heavy = replace(study, nominal=replace(c, demand=demand))
    result = branch_flow_conflict(heavy)
    assert result and result["nodal_mismatch_lower_bound_mva"] > 1.0
    assert verify_branch_flow_conflict(study, result["weights"]) is None
    assert verify_branch_flow_conflict(heavy, result["weights"])["weighted_gap_pu"] > 0


def test_stored_load_flow_controls_are_explicit_and_do_not_change_the_source(tmp_path):
    n = pp.network.create_four_substations_node_breaker_network()
    for svc in n.get_static_var_compensators(attributes=[]).index:
        n.update_static_var_compensators(id=svc, p=0.0, q=0.0)
    xml = n.save_to_string("XIIDM")
    for item, field, solved in [
        ('tapPosition="1"', "solvedTapPosition", 2),
        ('tapPosition="15"', "solvedTapPosition", 14),
        ('sectionCount="1"', "solvedSectionCount", 0),
    ]:
        xml = xml.replace(item + " ", f'{item} {field}="{solved}" ')
    path = tmp_path / "solved.xiidm"
    path.write_text(xml, encoding="utf-8")
    initial = path.read_bytes()
    options = dict(synchronous_component=1, hvdc_setpoints=True, **BANDS)
    scheduled = read_iidm_study(path, **options)
    stored = read_iidm_study(path, solved_controls=True, **options)
    assert "solved_controls" not in scheduled.nominal.assumptions
    changes = stored.nominal.assumptions["solved_controls"]
    assert {(c["equipment"], c["scheduled"], c["solved"]) for c in changes} == {
        ("ratio_tap_changers", 1, 2),
        ("phase_tap_changers", 15, 14),
        ("shunt_compensators", 1, 0),
    }
    assert path.read_bytes() == initial
    assert not np.array_equal(stored.nominal.branches.ratio, scheduled.nominal.branches.ratio)
    np.testing.assert_array_equal(stored.nominal.target_mw, scheduled.nominal.target_mw)
    reread = read_iidm_study(path, **options)
    np.testing.assert_array_equal(scheduled.nominal.branches.ratio, reread.nominal.branches.ratio)
    with pytest.raises(ValueError, match="booleans"):
        read_iidm_study(path, solved_controls=1, **options)


def test_partial_star_is_rejected_without_silent_terminal_loss(tmp_path):
    n = pp.network.create_ieee14()
    add_transformer(n)
    n.update_3_windings_transformers(id="T", connected3=False)
    path = tmp_path / "partial.xiidm"
    n.save(str(path), format="XIIDM")
    with pytest.raises(ValueError, match="three transformer terminals"):
        read_iidm_study(path, **BANDS)


def dynamic(n):
    xml = n.save_to_string("XIIDM")
    i = xml.index("/>", xml.index("<iidm:load "))
    mod = '<iidm:zipModel c0p="0.5" c1p="0.2" c2p="0.3" c0q="0.1" c1q="0.5" c2q="0.4"/>'
    xml = xml[:i] + ">" + mod + "</iidm:load>" + xml[i + 2 :]
    j = xml.index("/>", xml.index("<iidm:load ", i + len(mod) + 15))
    return xml[:j] + '><iidm:exponentialModel np="1.5" nq="2"/></iidm:load>' + xml[j + 2 :]


def test_nonlinear_load_solution_reaudits_full_power_and_derivatives(tmp_path):
    path = tmp_path / "curves.xiidm"
    path.write_text(dynamic(pp.network.create_ieee14()), encoding="utf-8")
    study = read_iidm_study(path, **BANDS)
    assert len(study.loads) == 2
    first = study.solve(max_updates=1)
    assert not first["ok"] and first["point"] is None and first["output"] is None
    r = study.solve()
    assert r["ok"] and r["audit"]["kkt"] < 1.0e-7 and r["load_updates"] > 1
    assert r["output"]["max_mismatch_mva"] < 1.0e-5
    assert screen_branch_outages(study)["closed_branches"] == 20
    c = study.nominal
    for model in study.loads:
        v = abs(r["output"]["voltage_kv"][model.bus]) / c.nominal_kv[model.bus]
        if model.name == "B2-L":
            p = 0.5 + 0.2 * v + 0.3 * v * v
            q = 0.1 + 0.5 * v + 0.4 * v * v
        else:
            p, q = v**1.5, v**2
        expected = model.nominal.real * p + 1j * model.nominal.imag * q
        assert r["output"]["voltage_load_mva"][model.name] == pytest.approx(expected)
        u = v * v
        fd = (model.value_and_slope(u + 1.0e-5)[0] - model.value_and_slope(u - 1.0e-5)[0]) / 2.0e-5
        assert model.value_and_slope(u)[1] == pytest.approx(fd)
    with pytest.raises(ValueError, match="positive"):
        study.solve(max_updates=0)


def test_current_recovery_proves_a_physical_solution_inside_a_tighter_voltage_box(tmp_path, capsys):
    n = pp.network.create_ieee14()
    n.update_lines(id="L9-14-1", connected1=False, connected2=False)
    n.create_loading_limits(
        element_id="L13-14-1",
        side="TWO",
        name="permanent",
        type="CURRENT",
        value=810.0,
        acceptable_duration=-1,
    )
    path = tmp_path / "radial.xiidm"
    n.save(str(path), format="XIIDM")
    study = read_iidm_study(path, **BANDS)
    c = study.nominal
    floor = c.grid.vm_min.copy()
    rated = c.current_limit_a.copy()
    assert not c.solve()["ok"]
    r = study.solve()
    assert r["ok"] and 0.0 < r["current_floor_fraction"] < 1.0
    np.testing.assert_array_equal(floor, c.grid.vm_min)
    np.testing.assert_array_equal(rated, c.current_limit_a)
    assert np.max(r["output"]["branch_current_a"] - rated) < 1.0e-3
    assert r["output"]["max_mismatch_mva"] < 1.0e-5
    from native_grid.__main__ import main

    args = [
        str(path),
        "--formulation",
        "iidm",
        "--voltage-band-pu",
        "0.8",
        "1.2",
        "--reactive-band-mvar",
        "-5000",
        "5000",
    ]
    output = tmp_path / "voltage.json"
    assert main([*args, "--solution", str(output)]) == 0
    capsys.readouterr()
    assert main([*args, "--verify-solution", str(output)]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["current_floor_fraction"] == r["current_floor_fraction"]

    # A true current constraint keeps the original bus limits and prices
    # only the rated end. The solution and its replay must use the same model.
    exact = study.with_terminal_limits()
    np.testing.assert_array_equal(exact.nominal.grid.vm_min, floor)
    case = exact.nominal
    j = list(case.branches.ids).index("L13-14-1")
    closed = (case.branches.fr >= 0) & (case.branches.to >= 0)
    k = int(closed[:j].sum())
    bus = case.branches.to[j]
    slope = (np.sqrt(3.0) * 810 * case.nominal_kv[bus] / (1000.0 * case.grid.base_mva)) ** 2
    assert case.terminal_limits[k] == pytest.approx([0.0, 0.0, 0.0, slope])
    point = tmp_path / "terminal.json"
    assert main([*args, "--terminal-limits", "--solution", str(point)]) == 0
    solved = json.loads(capsys.readouterr().out)
    assert solved["max_current_excess_a"] < 1e-3 and "current_floor_fraction" not in solved
    assert solved["assumptions"]["terminal_limits"]["current"] >= 1
    assert solved["assumptions"]["thermal_model"].startswith("per-terminal")
    assert main([*args, "--terminal-limits", "--verify-solution", str(point)]) == 0
    assert json.loads(capsys.readouterr().out)["stage"] == "verified"
    assert main([*args, "--verify-solution", str(point)]) == 1
    assert "assumptions" in json.loads(capsys.readouterr().out)["error"]
    changed = json.loads(point.read_bytes())
    changed["current_floor_fraction"] = 0.5
    point.write_text(json.dumps(changed))
    assert main([*args, "--terminal-limits", "--verify-solution", str(point)]) == 1
    assert "restriction" in json.loads(capsys.readouterr().out)["error"]

    # A mixed limit must stay below both curves across the entire box.
    from dataclasses import replace

    lo, hi = case.grid.vm_min[bus] ** 2, case.grid.vm_max[bus] ** 2
    assert lo < hi
    v2 = np.linspace(lo, hi, 101)
    for position in (lo / 2, lo, lo + (hi - lo) * 0.4, hi, 2 * hi):
        cap = c.active_limit_mw.copy()
        cap[j, 1] = c.grid.base_mva * np.sqrt(slope * position)
        mixture = replace(study, nominal=replace(c, active_limit_mw=cap)).with_terminal_limits()
        a, b = mixture.nominal.terminal_limits[k, 2:]
        maximum = slope * np.minimum(position, v2)
        assert np.all(a + b * v2 <= maximum + 1e-14)
        np.testing.assert_allclose((a + b * v2)[[0, -1]], maximum[[0, -1]], rtol=1e-13)
        if lo < position < hi:
            assert a > 0 and b > 0
            assert mixture.nominal.assumptions["terminal_limits"]["mixed_chords"] >= 1


def test_unbounded_equivalent_requires_valid_telemetry_and_opt_in(tmp_path):
    n = pp.network.create_ieee14()
    n.update_generators(id="B2-G", min_p=-1.79e308, max_p=1.79e308, target_p=32.0, p=-40.0, q=-35.0)
    path = tmp_path / "meter.xiidm"
    n.save(str(path), format="XIIDM")
    with pytest.raises(ValueError, match="active limits"):
        read_iidm_study(path, **BANDS)
    study = read_iidm_study(path, **BANDS, fix_unbounded_generators=True)
    assert study.nominal.assumptions["metered_generation"] == ["B2-G"]
    i = list(study.nominal.generator_ids).index("B2-G")
    assert study.nominal.target_mw[i] == 40.0
    r = study.solve()
    assert r["ok"] and r["output"]["generation_mva"][i] == pytest.approx(40.0 + 35.0j)
    n.update_generators(id="B2-G", q=1200.0)
    bad = tmp_path / "invalid.xiidm"
    n.save(str(bad), format="XIIDM")
    with pytest.raises(ValueError, match="metered dispatch"):
        read_iidm_study(bad, **BANDS, fix_unbounded_generators=True)


def test_hvdc_setpoints_use_active_direction_and_both_converter_losses(tmp_path):
    n = pp.network.create_four_substations_node_breaker_network()
    for svc in n.get_static_var_compensators(attributes=[]).index:
        n.update_static_var_compensators(id=svc, p=0.0, q=0.0)
    for reverse in [False, True]:
        if reverse:
            n.update_hvdc_lines(id="HVDC2", converters_mode="SIDE_1_INVERTER_SIDE_2_RECTIFIER")
        path = tmp_path / f"link{int(reverse)}.xiidm"
        n.save(str(path), format="XIIDM")
        study = read_iidm_study(path, synchronous_component=0, **BANDS, hvdc_setpoints=True)
        record = study.nominal.assumptions["hvdc_setpoints"]["HVDC2"]
        assert record["rectifier"] == ("LCC2" if reverse else "LCC1")
        assert record["send_mw"] == 80.0
        p = 80 * (1 - 0.011)
        assert record["receive_mw"] == pytest.approx((p - (p / 400.0) ** 2) * (1 - 0.011))
        if not reverse:
            assert study.solve()["ok"]
    with pytest.raises(ValueError, match="booleans"):
        read_iidm_study(path, hvdc_setpoints=1)


def test_star_snapshot_audits_only_external_terminals(tmp_path):
    from dataclasses import replace

    n = pp.network.create_ieee14()
    add_transformer(n)
    path = tmp_path / "audit.xiidm"
    n.save(str(path), format="XIIDM")
    c = read_iidm_study(path, **BANDS).nominal
    result = c.solve()
    assert result["ok"]
    out = result["output"]
    meters = out["branch_mva"].copy()
    legs = c.branches.to == c.grid.nb - 1
    assert legs.sum() == 3
    meters[legs, 1] = complex(np.nan, np.nan)
    snapshot = replace(
        c,
        source_voltage_kv=out["voltage_kv"],
        source_generation_mva=out["generation_mva"],
        source_demand_mva=c.grid.base_mva * (c.demand[: c.grid.nb] + 1j * c.demand[c.grid.nb :]),
        branches=replace(c.branches, measured=meters),
    )
    audit = snapshot.audit_snapshot()
    assert audit["measured_terminals"] == 43 and audit["max_mismatch_mva"] < 1.0e-5
    meters[legs, 0] += 3.0 + 4.0j
    assert snapshot.audit_snapshot()["max_terminal_error_mva"] == pytest.approx(5.0)


def test_missing_or_unphysical_load_model_parameters_return_errors():
    from types import SimpleNamespace

    from native_grid.iidm_devices import _voltage_load

    row = SimpleNamespace(p0=20.0, q0=10.0)
    zip_model = {f"c{i}{s}": 0.2 for i in range(3) for s in ("p", "q")}
    with pytest.raises(ValueError, match="ZIP coefficients"):
        _voltage_load(1, "load", row, "zipModel", zip_model)
    with pytest.raises(ValueError, match="voltage-dependent"):
        _voltage_load(1, "load", row, "exponentialModel", {"np": 1.0, "nq": -0.2})
    with pytest.raises(ValueError, match="parameter nq"):
        _voltage_load(1, "load", row, "exponentialModel", {"np": 0.0})
    with pytest.raises(ValueError, match="booleans"):
        read_iidm_study("irrelevant", control_svcs="False")


def test_converter_control_policies_are_directional_and_require_both_buses():
    from native_grid.iidm import _converter_exchanges, _fixed_transfers

    n = pp.network.create_four_substations_node_breaker_network()
    live = n.get_buses(attributes=[]).index
    local = n.get_lcc_converter_stations(attributes=["bus_id", "power_factor"])
    with pytest.raises(ValueError, match="connected converter pair"):
        _fixed_transfers(n, live, live.drop(local.loc["LCC2", "bus_id"]))
    n.create_extensions("hvdcAngleDroopActivePowerControl", id="HVDC2", droop=1.0, p0=0.0, enabled=True)
    with pytest.raises(ValueError, match="angle droop"):
        _fixed_transfers(n, live, live)
    n.remove_extensions("hvdcAngleDroopActivePowerControl", ["HVDC2"])
    n.create_extensions(
        "hvdcOperatorActivePowerRange", id="HVDC2", opr_from_cs1_to_cs2=75.0, opr_from_cs2_to_cs1=90.0
    )
    with pytest.raises(ValueError, match="invalid HVDC setpoint"):
        _fixed_transfers(n, live, live)
    n.update_hvdc_lines(id="HVDC2", converters_mode="SIDE_1_INVERTER_SIDE_2_RECTIFIER")
    active, _ = _fixed_transfers(n, live, live)
    net, _ = _converter_exchanges(n, "lcc_converter_stations", local, active, None)
    assert active["LCC1"] < 0 < active["LCC2"]
    np.testing.assert_allclose(net.imag, abs(net.real) * 4 / 3, rtol=1.0e-6)
    assert (net.imag > 0.0).all()


def test_vsc_local_injection_and_regulation_have_opposite_signs(tmp_path):
    n = pp.network.create_four_substations_node_breaker_network()
    for svc in n.get_static_var_compensators(attributes=[]).index:
        n.update_static_var_compensators(id=svc, p=0.0, q=0.0)

    def read_version(xml, component=0):
        path = tmp_path / "reactive.xiidm"
        path.write_text(xml, encoding="utf-8")
        return read_iidm_study(path, synchronous_component=component, **BANDS, hvdc_setpoints=True).nominal

    xml = n.save_to_string("XIIDM")
    prior = read_version(xml)
    assert prior.assumptions["voltage_regulating_vscs"] == []
    remote = read_version(xml, component=1)
    assert remote.assumptions["voltage_regulating_vscs"] == ["VSC1"]
    i = xml.index("</iidm:vscConverterStation>", xml.index('id="VSC2"'))
    insert = (
        '<iidm:voltageRegulation targetValue="25.0" mode="REACTIVE_POWER" regulating="true">'
        '<iidm:terminalRef id="VSC2"/></iidm:voltageRegulation>'
    )
    now = read_version(xml[:i] + insert + xml[i:])
    expected = np.zeros_like(prior.demand)
    bus_id = n.get_vsc_converter_stations(attributes=["bus_id"]).loc["VSC2", "bus_id"]
    expected[prior.grid.nb + list(prior.bus_ids).index(bus_id)] = (120 + 25) / prior.grid.base_mva
    np.testing.assert_allclose(now.demand - prior.demand, expected)
    with pytest.raises(ValueError, match="outside limits"):
        read_version(xml[:i] + insert.replace("25.0", "401.0") + xml[i:])
    with pytest.raises(ValueError, match="remote reactive"):
        read_version(xml[:i] + insert.replace("VSC2", "VSC1") + xml[i:])


def test_empty_physical_and_one_ended_voltage_intersections():
    from native_grid.iidm import read_iidm

    n = pp.network.create_ieee14()
    n.update_voltage_levels(id="VL1", high_voltage_limit=100.0)
    with pytest.raises(ValueError, match="empty voltage interval.*operating band"):
        read_iidm(n, **BANDS)
    n = pp.network.create_ieee14()
    n.update_lines(id="L1-2-1", connected2=False)
    n.create_loading_limits(
        element_id="L1-2-1", side="ONE", name="permanent", type="CURRENT", value=0.001, acceptable_duration=-1
    )
    with pytest.raises(ValueError, match="empty voltage interval.*one-ended"):
        read_iidm(n, **BANDS)


def test_active_only_rating_is_never_an_apparent_power_cut(tmp_path):
    from native_grid.iidm_diagnostics import bridge_flow_conflicts

    n = pp.network.create_ieee14()
    n.update_lines(id="L9-14-1", connected1=False, connected2=False)
    n.update_loads(id="B14-L", p0=0.0, q0=20.0)
    n.create_loading_limits(
        element_id="L13-14-1",
        side="TWO",
        name="permanent",
        type="ACTIVE_POWER",
        value=1.5,
        acceptable_duration=-1,
    )
    path = tmp_path / "active.xiidm"
    n.save(str(path), format="XIIDM")
    c = read_iidm_study(path, **BANDS).nominal
    j = list(c.branches.ids).index("L13-14-1")
    assert c.active_limit_mw[j, 1] == 1.5 and np.isinf(c.apparent_limit_mva[j, 1])
    assert c.grid.rate_a[j] == pytest.approx(1.5 / c.grid.base_mva)
    assert not bridge_flow_conflicts(c)
    voltage = c.nominal_kv.astype(complex)
    voltage[c.branches.to[j]] *= np.exp(0.2j)
    audit = c._physical(voltage, np.zeros(c.grid.ng, complex))
    excess = abs(audit["branch_mva"][j, 1].real) - 1.5
    assert excess > 1.0 and audit["max_active_excess_mw"] == pytest.approx(excess)


@pytest.mark.parametrize("extra", [[], ["--terminal-limits"]])
def test_cli_preserves_curve_identifiers_and_separate_physical_count(tmp_path, capsys, extra):
    from native_grid.__main__ import main

    n = pp.network.create_ieee14()
    add_transformer(n)
    path = tmp_path / "mixed.xiidm"
    path.write_text(dynamic(n), encoding="utf-8")
    output = tmp_path / "opf.json"
    assert (
        main(
            [
                *extra,
                "--formulation",
                "iidm",
                "--screen-outages",
                "--voltage-band-pu",
                "0.8",
                "1.2",
                "--reactive-band-mvar",
                "-5000",
                "5000",
                "--solution",
                str(output),
                str(path),
            ]
        )
        == 0
    )
    row = json.loads(capsys.readouterr().out)
    solution = json.loads(output.read_text())
    assert row["physical_buses"] == 14 and row["buses"] == 15
    assert len(solution["bus_ids"]) == 15
    assert set(row["voltage_dependent_loads"]) == set(solution["voltage_load_mva"]) == {"B2-L", "B3-L"}
    assert row["assumptions"]["transformer_stars"]["T"]["bus"] == solution["bus_ids"][-1]
    assert row["outage_screen"]["excluded_three_winding_transformers"] == ["T"]
    if extra:
        assert row["assumptions"]["terminal_limits"]["current"] > 0
        assert row["assumptions"]["terminal_limits"]["power"] > 0
    replay = [
        *extra,
        "--formulation",
        "iidm",
        "--voltage-band-pu",
        "0.8",
        "1.2",
        "--reactive-band-mvar",
        "-5000",
        "5000",
        "--verify-solution",
        str(output),
        str(path),
    ]
    assert main(replay) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["stage"] == "verified" and verified["physical_buses"] == 14
    assert verified["max_mismatch_mva"] < 1e-5
    solution["voltage_load_mva"]["B2-L"][0] += 0.01
    output.write_text(json.dumps(solution), encoding="utf-8")
    assert main(replay) == 1
    assert "B2-L" in json.loads(capsys.readouterr().out)["error"]
