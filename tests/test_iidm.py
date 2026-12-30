# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Optional PyPowSyBl exchange and physical-unit tests."""

import os
from pathlib import Path

import numpy as np
import pytest

from native_grid.iidm import read_iidm, study_switching

pp = pytest.importorskip("pypowsybl")

# IEEE-CDF defines neither voltage limits nor a finite slack reactive range.
BANDS = {"voltage_band_pu": (0.8, 1.2), "reactive_band_mvar": (-5_000.0, 5_000.0)}


def test_unmodeled_converter_on_ac_bus_cannot_disappear():
    n = pp.network.create_ieee14()
    n.create_dc_nodes(id=["dc1", "dc2"], nominal_v=[320.0, 320.0])
    n.create_voltage_source_converters(
        id="acdc",
        voltage_level_id="VL1",
        bus1_id="B1",
        dc_node1_id="dc1",
        dc_node2_id="dc2",
        regulating=False,
        control_mode="P_PCC",
        target_p=10.0,
        local_target_q=0.0,
        local_target_v_ac=140.0,
        target_v_dc=320.0,
        idle_loss=0.0,
        switching_loss=0.0,
        resistive_loss=0.0,
    )
    with pytest.raises(ValueError, match="unsupported in-service AC terminal on 'acdc'"):
        read_iidm(n, **BANDS)


@pytest.mark.parametrize(("fmt", "suffix"), [("XIIDM", ".xiidm"), ("PSS/E", ".raw")])
def test_exchange_file_roundtrip(tmp_path, fmt, suffix):
    original = pp.network.create_ieee14()
    path = tmp_path / ("case" + suffix)
    original.save(str(path), format=fmt)
    assert path.is_file()
    case = read_iidm(path, **BANDS)
    assert (case.grid.nb, case.grid.ne, case.grid.ng) == (14, 20, 5)
    assert case.grid.base_mva * case.demand[:14].sum() == pytest.approx(259.0)
    assert case.grid.base_mva * case.demand[14:].sum() == pytest.approx(73.5)
    assert case.target_mw.sum() == pytest.approx(272.4)
    result = case.solve(tol=1.0e-8)
    assert result["ok"], result["audit"]
    output = result["output"]
    assert output["max_mismatch_mva"] < 1.0e-5
    assert output["max_current_excess_a"] == 0.0
    assert output["branch_mva"].shape == (20, 2)
    assert output["generation_mva"].real.sum() > 259.0
    assert result["audit"]["cost"] == pytest.approx(output["squared_redispatch_mw2"], abs=1.0e-5)


@pytest.mark.parametrize(("fmt", "suffix"), [("XIIDM", ".xiidm"), ("PSS/E", ".raw"), ("CGMES", ".zip")])
def test_iidm_batch_command_exports_independently_replayable_solution(
    tmp_path, capsys, fmt, suffix, monkeypatch
):
    import hashlib
    import json

    from native_grid.__main__ import main

    network = pp.network.create_ieee9() if fmt == "CGMES" else pp.network.create_ieee14()
    source = tmp_path / ("case" + suffix)
    network.save(str(source), format=fmt)
    output = tmp_path / "dispatch.json"
    args = [
        "--formulation",
        "iidm",
        "--voltage-band-pu",
        "0.8",
        "1.2",
        "--reactive-band-mvar",
        "-5000",
        "5000",
    ]
    assert main([*args, str(tmp_path), "--solution", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert report["stage"] == "solved" and report["ok"]
    assert report["assumptions"]["voltage_band_pu"] == [0.8, 1.2]
    payload = json.loads(output.read_bytes())
    original = read_iidm(source, **BANDS)
    try:
        measured = original.audit_snapshot()
    except ValueError:
        assert not report["snapshot_audit"]["available"] and report["snapshot_audit"]["reason"]
    else:
        assert report["snapshot_audit"]["available"]
        assert report["snapshot_audit"]["terminals"] == measured["measured_terminals"]
        assert report["snapshot_audit"]["max_terminal_error_mva"] == measured["max_terminal_error_mva"]
        assert report["snapshot_audit"]["max_active_excess_mw"] == measured["max_active_excess_mw"]
    assert payload["bus_ids"] == original.bus_ids.tolist()
    assert payload["generator_ids"] == original.generator_ids.tolist()
    assert payload["branch_ids"] == original.branches.ids.tolist()

    def decode(name):
        z = np.array(payload[name])
        return z[..., 0] + 1j * z[..., 1]

    audit = original._physical(decode("voltage_kv"), decode("generation_mva"))
    np.testing.assert_allclose(decode("branch_mva"), audit["branch_mva"], atol=1.0e-9)
    np.testing.assert_allclose(payload["branch_current_a"], audit["branch_current_a"], atol=1.0e-9)
    assert audit["max_mismatch_mva"] == pytest.approx(report["max_mismatch_mva"], abs=1.0e-9)
    saved = output.read_bytes()
    assert main([*args, str(source), "--solution", str(output)]) == 1
    assert output.read_bytes() == saved
    capsys.readouterr()
    replay = [*args, str(source), "--verify-solution", str(output)]
    from native_grid.api import OpfSolver
    from native_grid.iidm_devices import read_iidm_study
    from native_grid.solution import verify_solution

    monkeypatch.setattr(OpfSolver, "__init__", lambda *a, **k: pytest.fail("unexpected solve"))
    study = read_iidm_study(source, voltage_band_pu=(0.8, 1.2), reactive_band_mvar=(-5000, 5000))
    expected = dict(report, assumptions=study.nominal.assumptions)
    assert verify_solution(str(output), study, expected)[0]["ok"]
    with pytest.raises(ValueError, match="KKT tolerance"):
        verify_solution(output, study, expected, requested_tol=1e-9)
    assert main(replay) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["stage"] == "verified" and checked["kkt"] == report["kkt"]
    assert checked["solution_sha256"] == hashlib.sha256(saved).hexdigest()
    if not np.isfinite(original.current_limit_a).any():
        changed = dict(payload, current_floor_fraction=0.5)
        output.write_text(json.dumps(changed), encoding="utf-8")
        assert main(replay) == 1
        assert "rated closed branch" in json.loads(capsys.readouterr().out)["error"]
    for change in (
        lambda r: r["bus_ids"].reverse(),
        lambda r: r["point"]["lam_g"].__setitem__(0, 1e4),
        lambda r: r["generation_mva"][0].__setitem__(0, 1e6),
        lambda r: r["branch_mva"][0][0].__setitem__(0, 1e6),
        lambda r: r["branch_current_a"][0].__setitem__(1, 1e6),
        lambda r: r.__setitem__("current_floor_fraction", 1.2),
        lambda r: r["assumptions"].__setitem__("synchronous_component", 9),
    ):
        changed = json.loads(saved)
        change(changed)
        output.write_text(json.dumps(changed), encoding="utf-8")
        assert main(replay) == 1
        assert json.loads(capsys.readouterr().out)["stage"] == "error"


def test_iidm_invalid_file_preserves_next_record_and_does_not_silently_change_model(tmp_path, capsys):
    import json

    from native_grid.__main__ import main

    bad = tmp_path / "broken.xiidm"
    bad.write_text("invalid equipment record", encoding="utf-8")
    good = tmp_path / "case.xiidm"
    pp.network.create_ieee14().save(str(good), format="XIIDM")
    args = ["--voltage-band-pu", "0.8", "1.2", "--reactive-band-mvar", "-5000", "5000"]
    assert main(["--formulation", "iidm", *args, "--validate-only", str(bad), str(good)]) == 1
    invalid, valid = map(json.loads, capsys.readouterr().out.splitlines())
    assert invalid["stage"] == "error" and not invalid["ok"] and invalid["input_sha256"]
    assert valid["stage"] == "parsed" and valid["ok"]
    with pytest.raises(SystemExit):
        main(["--formulation", "pglib", *args, str(good)])
    for paths in (["--validate-only", str(good)], [str(good), str(bad)]):
        with pytest.raises(SystemExit):
            main(["--formulation", "iidm", "--solution", str(tmp_path / "out.json"), *paths])


def test_infeasible_iidm_leaf_is_reported_without_creating_a_solution(tmp_path, capsys):
    import json

    from native_grid.__main__ import main

    n = pp.network.create_ieee14()
    # Leave only one feeder, then demand more than it can transfer within the voltage band.
    n.update_lines(id="L9-14-1", connected1=False, connected2=False)
    n.update_loads(id="B14-L", p0=1300.0, q0=650.0)
    n.create_loading_limits(
        element_id="L13-14-1",
        side="TWO",
        name="permanent",
        type="APPARENT_POWER",
        value=100.0,
        acceptable_duration=-1,
    )
    f = tmp_path / "radial.xiidm"
    n.save(str(f), format="XIIDM")
    destination = tmp_path / "redispatch.json"
    args = [
        "--formulation",
        "iidm",
        "--component",
        "0",
        "--fixed-svcs",
        "--screen-outages",
        "--voltage-band-pu",
        "0.8",
        "1.2",
        "--reactive-band-mvar",
        "-5000",
        "5000",
        "--solution",
        str(destination),
        str(f),
    ]
    assert main(args) == 1
    r = json.loads(capsys.readouterr().out)
    assert r["stage"] == "failed" and r["reason"] and not r["ok"]
    assert r["assumptions"]["synchronous_component"] == 0 and not r["control_svcs"]
    assert r["radial_voltage_conflicts"] and not destination.exists()
    (cut,) = r["bridge_flow_conflicts"]
    assert cut["buses"] == 1 and cut["side"] == 2 and cut["capacity_mva_upper_bound"] == 100.0
    assert cut["required_mva_lower_bound"] > 1400.0
    assert "L13-14-1" in r["outage_screen"]["islanding"]
    assert any(h["outage"] == "L13-14-1" for h in r["outage_screen"]["conflicts"])


def test_cgmes_roundtrip_preserves_pi_model_and_redispatch(tmp_path):
    network = pp.network.create_ieee9()
    before = read_iidm(network, **BANDS)
    path = tmp_path / "cim.zip"
    network.save(str(path), format="CGMES")
    case = read_iidm(path, **BANDS)
    assert (case.grid.nb, case.grid.ne, case.grid.ng) == (9, 9, 3)
    assert case.grid.base_mva * case.demand[:9].sum() == pytest.approx(315.0)
    np.testing.assert_allclose(case.demand, before.demand)
    for key in ("Gff", "Bff", "Gft", "Bft", "Gtf", "Btf", "Gtt", "Btt"):
        np.testing.assert_allclose(getattr(case.grid, key), getattr(before.grid, key), atol=1e-8)
    result = case.solve(tol=1.0e-8)
    assert result["ok"], result["audit"]
    assert result["output"]["max_mismatch_mva"] < 1e-5


def test_cgmes_asymmetric_shunt_changes_are_visible_to_the_audit(tmp_path):
    # PyPowSyBl 1.18 splits a line's total charging equally on CGMES export.
    # The IIDM reader must honor terminal values in the actual incoming file.
    original = pp.network.create_ieee14()
    before = read_iidm(original, **BANDS)
    path = tmp_path / "asymmetric.zip"
    original.save(str(path), format="CGMES")
    loaded = pp.network.load(str(path))
    after = read_iidm(loaded, **BANDS)
    lines = loaded.get_lines()
    np.testing.assert_allclose(after.branches.y1[: len(lines)].imag, lines.b1)
    np.testing.assert_allclose(after.branches.y2[: len(lines)].imag, lines.b2)
    np.testing.assert_allclose(before.demand, after.demand)
    if not np.allclose(before.grid.Bff, after.grid.Bff):
        assert after.audit_snapshot()["max_terminal_error_mva"] > 1.0


def test_tie_lines_use_both_series_halves_and_external_shunts():
    network = pp.network.create_eurostag_tutorial_example1_with_tie_lines_and_areas()
    case = read_iidm(network, synchronous_component=0, **BANDS)
    assert case.assumptions["paired_ac_tie_lines"] == 2
    result = case.solve()
    assert result["ok"]
    voltage = result["output"]["voltage_kv"]
    b = case.branches
    boundaries = network.get_boundary_lines()
    for row in network.get_tie_lines(attributes=["boundary_line1_id", "boundary_line2_id"]).itertuples():
        j = list(b.ids).index(row.Index)
        ends = boundaries.loc[[row.boundary_line1_id, row.boundary_line2_id]]
        z = ends.r.to_numpy() + 1j * ends.x.to_numpy()
        y = ends.g.to_numpy() + 1j * ends.b.to_numpy()
        v = voltage[[b.fr[j], b.to[j]]]
        assert b.z[j] == pytest.approx(z.sum())
        series = (v[0] - v[1]) / z.sum()
        expected = v * np.conj([series, -series] + v * y)
        np.testing.assert_allclose(result["output"]["branch_mva"][j], expected, atol=1.0e-7)


def test_invalid_operating_bands_are_rejected():
    network = pp.network.create_eurostag_tutorial_example1_with_tie_lines_and_areas()
    with pytest.raises(ValueError, match="band"):
        read_iidm(network, reactive_band_mvar=(np.nan, 0.0))
    with pytest.raises(ValueError, match="band"):
        read_iidm(network, voltage_band_pu=(-1.0, 1.2))
    for bad in (True, np.bool_(True), 100 + 0j, np.nan, "100"):
        with pytest.raises(ValueError, match="MVA base"):
            read_iidm(network, base_mva=bad)
        with pytest.raises(ValueError, match="band"):
            read_iidm(network, reactive_band_mvar=(bad, 150.0))


@pytest.mark.parametrize(
    "model",
    [
        '<iidm:exponentialModel np="1" nq="2"/>',
        '<iidm:zipModel c0p="0" c1p="0" c2p="1" c0q="1" c1q="0" c2q="0"/>',
    ],
)
def test_load_model_must_not_be_dropped(model):
    xml = pp.network.create_ieee14().save_to_string("XIIDM")
    i = xml.index("/>", xml.index("<iidm:load "))
    xml = xml[:i] + ">" + model + "</iidm:load>" + xml[i + 2 :]
    network = pp.network.load_from_string("case.xiidm", xml)
    with pytest.raises(ValueError, match="voltage-dependent"):
        read_iidm(network, **BANDS)


def test_missing_limits_unselected_island_and_unit_modes():
    network = pp.network.create_ieee14()
    with pytest.raises(ValueError, match="voltage"):
        read_iidm(network)
    with pytest.raises(ValueError, match="reactive"):
        read_iidm(network, voltage_band_pu=(0.8, 1.2))
    case = read_iidm(network, **BANDS)
    with pytest.raises(ValueError, match="operating point"):
        case.audit_snapshot()
    with pytest.raises(ValueError, match="no buses"):
        read_iidm(network, synchronous_component=512, **BANDS)
    network.per_unit = True
    with pytest.raises(ValueError, match="physical-unit"):
        read_iidm(network, **BANDS)


def test_disconnected_terminal_is_a_shunt():
    network = pp.network.create_ieee14()
    line = network.get_lines().iloc[0]
    network.update_lines(id=line.name, connected2=False)
    case = read_iidm(network, **BANDS)
    assert case.grid.ne == 19
    assert case.assumptions["open_branches"] == 1
    i = np.flatnonzero(case.branches.ids == line.name).item()
    assert case.branches.to[i] == -1
    assert case.grid.bs_pu[case.branches.fr[i]] != 0.0
    sf, st = case.branches.flows(case.source_voltage_kv)[i]
    assert st == 0.0
    z = line.r + 1j * line.x
    y2 = line.g2 + 1j * line.b2
    equivalent = line.g1 + 1j * line.b1 + y2 / (1 + y2 * z)
    assert sf == pytest.approx(np.conj(equivalent) * abs(case.source_voltage_kv[case.branches.fr[i]]) ** 2)


def _rte_files():
    directory = os.environ.get("NATIVE_GRID_THT")
    if not directory:
        pytest.skip("set NATIVE_GRID_THT to run the RTE snapshot tests")
    files = sorted(Path(directory).glob("*/network.xiidm"))
    assert files, f"No RTE snapshots under {directory}"
    return files


def test_stored_rte_flows_if_available():
    files = _rte_files()
    network = pp.network.load(str(files[0]))
    with pytest.raises(ValueError, match="synchronous_component"):
        read_iidm(network, **BANDS)
    case = read_iidm(network, synchronous_component=0, **BANDS)
    audit = case.audit_snapshot()
    assert audit["measured_terminals"] == 2 * case.grid.ne + case.assumptions["open_branches"]
    assert audit["max_terminal_error_mva"] < 1.0e-5
    assert case.assumptions["curve_boxes"] > 0
    assert case.assumptions["current_ratings"] > 0
    assert case.assumptions["buses_without_voltage_floor"] > 0
    voltage = case.source_voltage_kv / case.nominal_kv
    grid = case.grid
    vf, vt = voltage[grid.f_idx], voltage[grid.t_idx]
    yff, yft = grid.Gff + 1j * grid.Bff, grid.Gft + 1j * grid.Bft
    ytf, ytt = grid.Gtf + 1j * grid.Btf, grid.Gtt + 1j * grid.Btt
    normalized = np.column_stack((vf * np.conj(yff * vf + yft * vt), vt * np.conj(ytf * vf + ytt * vt)))
    through = (case.branches.fr >= 0) & (case.branches.to >= 0)
    np.testing.assert_allclose(normalized * grid.base_mva, audit["branch_mva"][through], atol=1.0e-6)


def test_radial_voltage_conflict_is_independent_of_redispatch():
    # A two-bus line with no load and no shunts forces equal voltage at
    # both ends. The load-side interval cannot be reached from the source.
    from types import SimpleNamespace

    from native_grid.iidm import IidmCase

    from native_grid import Grid

    grid = Grid.from_pi(
        name="radial",
        base_mva=100.0,
        slack=0,
        shunt=[0j, 0j],
        vm=[[0.9, 1.0], [1.02, 1.1]],
        generator_bus=[0],
        pg=[[0, 1]],
        qg=[[-1, 1]],
        costs=[[1, 0, 0]],
        fr=[0],
        to=[1],
        impedance=[0.01 + 0.1j],
        y_fr=[0j],
        y_to=[0j],
        tap=[1.0],
        shift=[0.0],
        rate=[0.0],
    )
    model = SimpleNamespace(grid=grid, demand=np.zeros(4), bus_ids=["parent", "leaf"])
    (conflict,) = IidmCase.radial_voltage_conflicts(model)
    assert conflict["required_neighbor_pu"] == pytest.approx((1.02, 1.1))
    assert conflict["allowed_neighbor_pu"] == pytest.approx((0.9, 1.0))
    grid.vm_max[0] = 1.03
    assert not IidmCase.radial_voltage_conflicts(model)


def test_diagnostic_never_claims_a_hard_solution():
    network = pp.network.create_ieee14()
    case = read_iidm(network, **BANDS)
    result = case.diagnose()
    assert not result["ok"] and result["diagnostic_ok"]
    assert result["output"]["max_mismatch_mva"] < 1.0e-5
    assert case.solve()["ok"]


def test_svc_regulation_uses_local_voltage_and_preserves_metered_injection():
    n = pp.network.create_ieee14()
    n.create_static_var_compensators(
        id="svc",
        voltage_level_id="VL1",
        bus_id="B1",
        b_min=-0.001,
        b_max=0.002,
        regulating=True,
        regulation_mode="VOLTAGE",
        # 1.18 requires the legacy local target when creating the device.
        target_v=140.0,
    )
    n.update_static_var_compensators(id="svc", p=0.0, q=-65.0)
    fixed = read_iidm(n, control_svcs=False, **BANDS)
    case = read_iidm(n, **BANDS)
    assert case.grid.ng == fixed.grid.ng + 1
    assert case.generator_ids[-1] == "svc"
    assert case.source_generation_mva[-1] == 65j
    g = case.grid
    bus = g.gen_bus_idx[-1]
    assert case.source_demand_mva.imag[bus] - fixed.source_demand_mva.imag[bus] == pytest.approx(65.0)
    v2 = (case.nominal_kv[bus] * g.vm_min[bus]) ** 2
    assert g.qg_min[-1] * g.base_mva == pytest.approx(-0.001 * v2)
    assert g.qg_max[-1] * g.base_mva == pytest.approx(0.002 * v2)
    result = case.solve()
    assert result["ok"]
    out = result["output"]
    assert out["generation_mva"][-1].real == pytest.approx(0.0, abs=1.0e-7)
    assert -0.001 <= out["svc_siemens"][0] <= 0.002
    assert out["max_svc_excess_mvar"] == 0.0


def test_switch_study_keeps_successful_original_without_trials(tmp_path):
    n = pp.network.create_ieee14()
    with pytest.raises(ValueError, match="offline"):
        study_switching(n)
    f = tmp_path / "base.xiidm"
    n.save(str(f), format="XIIDM")
    data = f.read_bytes()
    study = study_switching(f, **BANDS)
    assert study.original["ok"]
    assert study.best_trial is None and not study.trials
    assert f.read_bytes() == data


def test_rte_offline_studies_if_available():
    import hashlib

    from native_grid.iidm import _connected_injections
    from native_grid.iidm_diagnostics import bridge_flow_conflicts

    files = _rte_files()
    changes = set()
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).digest()
        study = study_switching(path, synchronous_component=0, **BANDS)
        assert digest == hashlib.sha256(path.read_bytes()).digest()
        assert study.base.assumptions["unlimited_rating_sentinels"] > 0
        assert study.base.audit_snapshot()["max_terminal_error_mva"] < 1.0e-5
        if study.original["ok"]:
            assert not bridge_flow_conflicts(study.base)
            changes.add(None)
            solution = study.original
        else:
            assert study.base.radial_voltage_conflicts() or bridge_flow_conflicts(study.base)
            trial = study.best_trial
            assert trial is not None, [(t.reason, t.rejected) for t in study.trials]
            assert not bridge_flow_conflicts(trial.case)
            changes.add(trial.open)
            n = pp.network.load(str(path))
            before = _connected_injections(n, study.base)
            n.update_switches(id=trial.breaker_id, open=trial.open)
            replay = read_iidm(n, synchronous_component=0, **BANDS)
            assert before == _connected_injections(n, replay)
            np.testing.assert_array_equal(replay.bus_ids, trial.case.bus_ids)
            np.testing.assert_array_equal(replay.generator_ids, trial.case.generator_ids)
            np.testing.assert_array_equal(replay.demand, trial.case.demand)
            for key in ("Gff", "Gft", "Gtf", "Gtt", "Bff", "Bft", "Btf", "Btt", "gs_pu", "bs_pu", "rate_a"):
                np.testing.assert_allclose(getattr(replay.grid, key), getattr(trial.case.grid, key))
            solution = trial.solution
        out = solution["output"]
        assert solution["ok"] and solution["audit"]["kkt"] < 1.0e-7
        assert out["max_voltage_excess_pu"] < 1.0e-6
        assert out["max_mismatch_mva"] < 1.0e-5
        assert out["max_current_excess_a"] < 1.0e-3
        assert out["max_svc_excess_mvar"] < 1.0e-4
    if len(files) >= 4:
        assert changes == {True, False, None}
