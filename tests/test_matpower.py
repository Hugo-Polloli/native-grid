# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Source-indexed MATPOWER ingestion and round-trip AC checks."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from native_grid.__main__ import main
from native_grid.matpower import _angle_limits

from native_grid import Grid, load_matpower, read_matpower

# Generator 1 is off, branch 2 touches an isolated bus, generator 3 provides
# cheap energy up to a kink. The source reference angle is not zero.
DATA = b"""function mpc = external_ids()
mpc.version = '2';
mpc.baseMVA = 50;
mpc.bus = [
  90, 1, 45, 9, 0, 0, 1, 1, 0, 115, 1, 1.10, .90;
  22 4 1 1 0 0 1 1 15 115 1 1.1 .9;
  7 3 0 0 1.2 -1.5 1 1 13 115 1 1.10 .90
];
mpc.gen = [
  90 1 1 50 -50 1 50 0 90 0;
  90 1 1 50 -50 1 50 1 100 0;
  7 2 0 50 -50 1 50 2 100 3;
  22 10 5 10 0 1 50 1 10 0;
];
mpc.branch = [
  7 90 .01 .08 .02 100 110 120 1.04 4 1 -40 40;
  7 22 0 0 0 0 0 0 0 0 1 0 0;
  90 7 0 0 0 0 0 0 0 0 0 0 0;
];
mpc.gencost = [
  2 0 0 1 3 0 0 0 0 0;
  2 0 0 3 1e-2 16 18 0 0 0;
  1 0 0 3 0 7 30 157 ... % slope 5 then 50
      100 3657;
  2 0 0 2 50 0 0 0 0 0;
];
mpc.bus_name = {'East 75%'; 'D''Arcy'; 'Ref'};
end
"""


def test_external_rows_piecewise_cost_and_tapped_branch():
    case = read_matpower(DATA)
    np.testing.assert_array_equal(case.bus_rows, [0, 2])
    np.testing.assert_array_equal(case.gen_rows, [1, 2])
    np.testing.assert_array_equal(case.branch_rows, [0])
    np.testing.assert_array_equal(case.slot_owner, [0, 1, 1])
    np.testing.assert_array_equal(case.grid.pg_min, [0, 0.06, 0])
    np.testing.assert_array_equal(case.grid.qg_max, [1, 1, 0])
    np.testing.assert_array_equal(case.demand, [0.9, 0, 0.18, 0])
    assert case.labels["bus_name"] == ("East 75%", "D'Arcy", "Ref")
    assert case.grid.c2[0] == 25
    assert case.grid.c1[1] == 250
    result = case.solve(tol=1.0e-8)
    assert result["ok"], result["audit"]
    output = result["output"]
    bus, gen, branch = (output[key] for key in ("bus", "gen", "branch"))
    np.testing.assert_allclose(gen[[0, 3], 1:3], 0.0)
    np.testing.assert_allclose(branch[1:, 13:17], 0.0)
    np.testing.assert_array_equal(bus[1], case.bus[1])
    assert bus[2, 8] == pytest.approx(13.0)
    assert gen[2, 1] == pytest.approx(30.0, abs=1.0e-4)
    p = gen[1, 1]
    assert output["objective"] == pytest.approx(0.01 * p * p + 16 * p + 18 + 157, abs=0.002)
    assert output["branch_losses_mw"] > 0.0
    assert output["max_mismatch_mva"] < 1.0e-5
    assert branch[0, 13] == pytest.approx(gen[2, 1] - 1.2 * bus[2, 7] ** 2, abs=1.0e-5)
    assert branch[0, 16] == pytest.approx(gen[1, 2] - 9.0, abs=1.0e-5)
    perturbed = replace(result["point"], x=result["point"].x.copy())
    perturbed.x[2] += 0.01
    assert case.export(perturbed)["max_violation_pu"] > 0.01


def test_reference_audit_recovers_source_cost_and_rejects_bad_prices(tmp_path):
    pytest.importorskip("gmpy2")
    import runpy

    reference = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks" / "check_matpower.py"))
    path = tmp_path / "external_ids.m"
    path.write_bytes(DATA)
    row = reference["benchmark"](path, "matpower")
    assert row["ok"] and row["reference"]["residual"] < 1e-9, row
    case = read_matpower(DATA)
    result = case.solve(tol=1.0e-9)
    assert result["ok"]
    p = result["output"]["gen"][1, 1]
    assert row["reference"]["objective"] == pytest.approx(0.01 * p**2 + 16 * p + 18 + 157, abs=1e-5)
    point = result["point"]
    changed = replace(point, lam_g=point.lam_g.copy())
    changed.lam_g[0] += 0.01
    failed = reference["check_point"](case, changed)
    assert failed["stationarity"] >= 0.009 and failed["balance"] < 1e-9
    changed = replace(point, x=point.x.copy())
    changed.x[2] += 1e-3
    assert reference["check_point"](case, changed)["balance"] > 1e-3
    changed.x[2] = np.nan
    with pytest.raises(ValueError, match="nonfinite point"):
        reference["check_point"](case, changed)


def test_unrated_zero_angle_pair_fixed_output_and_negative_generation():
    raw = DATA.replace(b"100 110 120 1.04 4 1 -40 40", b"0 0 0 0 0 1 0 0")
    raw = raw.replace(b"50 1 100 0", b"50 1 0 -10").replace(b"50 2 100 3", b"50 2 45 45")
    with pytest.raises(ValueError, match="constant power factor"):
        read_matpower(raw)
    grid, bounds, _ = load_matpower(raw)
    assert bounds[0, 0] < -np.pi and bounds[0, 1] > np.pi
    assert not grid.has_rate_mask.any() and grid.tap_ratio[0] == 1.0
    np.testing.assert_array_equal(grid.free_pg_mask, [True, False])
    fixed = read_matpower(raw.replace(b"50 1 0 -10", b"50 1 0 0"))
    assert not fixed.grid.free_pg_mask.any()
    assert fixed.grid.cost_scale == 1.0


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (b"'2'", b"'1'", "version"),
        (b"50;", b"0;", "baseMVA"),
        (b"50;", b"50; mpc.baseMVA = 100;", "duplicate"),
        (b"50;", b"50; mpc.A = [1 2];", "unsupported"),
        (b"50;", b"50; delete('file');", "literal"),
        (b"45, 9", b"4+41, 9", "literal"),
        (b"45, 9", b"NaN, 9", "literal"),
        (b"45, 9", b"1e500, 9", "nonfinite"),
        (b"45, 9", b"45,", "missing element"),
        (b"22 4", b"7 4", "duplicate bus"),
        (b"22 4", b"22 1", "zero series impedance|disconnected"),
        (b"90, 1,", b"90, 3,", "reference"),
        (b"7 90 .01", b"9 90 .01", "unknown bus"),
        (b"7 90 .01", b"7 90.5 .01", "integer"),
        (b".01 .08", b"0 0", "impedance"),
        (b"1 -40 40", b"1 -40 -50", "angle"),
        (b"1 -40 40", b"1 -370 -380", "angle"),
        (b"1 -40 40", b"1 380 370", "angle"),
        (b"3 1e-2", b"4 1e-2", "gencost"),
        (b"3 1e-2", b"3 -1e-2", "nonconvex"),
        (b"100 3657", b"100 200", "nonconvex"),
        (b"100 3657", b"20 3657", "increase"),
        (b"50 2 100 3", b"50 2 2 3", "inverted generator"),
        (b"1.10, .90", b"1.10, 1.2", "voltage"),
    ],
)
def test_bad_data_and_executable_expressions_fail_closed(old, new, reason):
    assert old in DATA
    with pytest.raises(ValueError, match=reason):
        read_matpower(DATA.replace(old, new, 1))


def test_angle_limits_follow_make_a_ang_and_labels_are_unicode():
    limits = _angle_limits(np.array([[-360, 40], [-40, 360], [-360, 360], [-361, 0], [0, 361]]))
    np.testing.assert_allclose(
        np.rad2deg(limits),
        [
            [-360, 40],
            [-40, 360],
            [-np.inf, np.inf],
            [-np.inf, 0],
            [0, np.inf],
        ],
    )
    label = read_matpower(DATA.replace(b"East", b"R\xe9gion")).labels["bus_name"][0]
    assert label == "Région 75%"
    assert label.encode("utf-8").decode() == label
    with pytest.raises(ValueError, match="nonconvex"):
        read_matpower(DATA.replace(b"0 7 30 157", b"0 0 30 4e-10").replace(b"100 3657", b"100 0"))


@pytest.mark.parametrize(
    "bad",
    [
        {"slack": 0.5},
        {"base_mva": True},
        {"base_mva": 100 + 0j},
        {"tap": [1.0e200]},
        {"tap": [1.0e-200]},
        {"fr": [0.2]},
        {"generator_bus": [0, 0]},
        {"rate": [1.0e-200]},
        {"rate": [2.0, 3.0]},
        {"vm": [[0.9, 1.1]]},
        {"y_fr": [[1e-3]]},
        {"costs": [[1, 0]]},
        {"costs": [[-1.0, 0, 0]]},
        {"pg": [[-1.79e308, 1.79e308]]},
    ],
)
def test_grid_factory_rejects_malformed_input_and_copies_source_arrays(bad):
    tap = np.array([1.0])
    kwargs = {
        "name": "two",
        "base_mva": 100.0,
        "slack": 0,
        "shunt": [0j, 0j],
        "vm": [[0.9, 1.1], [0.9, 1.1]],
        "generator_bus": [0],
        "pg": [[0.0, 1.0]],
        "qg": [[-1.0, 1.0]],
        "costs": [[1.0, 0.0, 0.0]],
        "fr": [0],
        "to": [1],
        "impedance": [0.01 + 0.1j],
        "y_fr": [0.01j],
        "y_to": [0.01j],
        "tap": tap,
        "shift": [0],
        "rate": [1.0],
    }
    with pytest.raises(ValueError):
        Grid.from_pi(**(kwargs | bad))
    grid = Grid.from_pi(**kwargs)
    tap[0] = 2.0
    assert grid.tap_ratio[0] == 1.0


def test_strict_ac_audit_from_cli_and_failure_does_not_export(tmp_path, capsys):
    path = tmp_path / "strict.m"
    path.write_bytes(DATA)
    out = tmp_path / "dispatch.json"
    assert main([str(path), "--kkt-tol", "1e-9", "--solution", str(out)]) == 0
    solution = json.loads(out.read_text())
    assert solution["kkt"] < solution["kkt_tol"] == 1e-9
    assert solution["kkt_model"] == "matpower_pi"
    assert solution["normalized_kkt"] < 1e-7
    expected = solution["seed_iters"]
    for step in solution["refinement"]:
        status = step["ipm_status"]
        expected += status if status >= 0 else -status - 1
    assert solution["iterations"] == expected
    assert solution["max_mismatch_mva"] < 1e-6
    assert solution["baseMVA"] == 50
    assert main([str(path), "--kkt-tol", "1e-25", "--solution", str(tmp_path / "failed.json")]) == 1
    assert not (tmp_path / "failed.json").exists()
    failed = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert not failed["ok"] and failed["stage"] == "failed"
    for extra in [
        ["--kkt-tol", "0"],
        ["--kkt-tol", "nan"],
        ["--kkt-tol", "1e-9", "--validate-only"],
        ["--kkt-tol", "1e-9", "--formulation", "iidm"],
    ]:
        with pytest.raises(SystemExit):
            main([str(path), *extra])


def test_hard_refinement_never_promotes_a_failed_audit():
    case = read_matpower(DATA)
    for tol in (0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            case.solve(tol=tol)
    for steps in (-1, 0, True):
        with pytest.raises(ValueError):
            case.solve(tol=1e-9, max_steps=steps)
    result = case.solve(tol=1e-9, max_steps=1)
    assert not result["ok"] and result["output"] is None and result["point"] is None
    normal = case.solve()
    tight = case.solve(tol=1e-9)
    assert normal["ok"] and tight["ok"]
    assert tight["audit"]["ok"] and max(tight["audit"]["ineq"], tight["audit"]["kkt"]) < 1e-9
    assert abs(tight["output"]["objective"] - normal["output"]["objective"]) < 2e-3
    point = tight["point"]
    assert case.audit(point, tol=1e-9) == tight["audit"]
    for field in ("x", "lam_g", "lam_x", "angle"):
        with pytest.raises(ValueError):
            case.audit(replace(point, **{field: getattr(point, field)[:-1]}))
        with pytest.raises(ValueError):
            case.audit(replace(point, **{field: None}))
    changed = replace(point, lam_g=point.lam_g.copy())
    changed.lam_g[0] += 1e-3
    assert not case.audit(changed, tol=1e-9)["ok"]
    wrong_tap = replace(case, branch=case.branch.copy())
    wrong_tap.branch[case.branch_rows[0], 8] *= 1.01
    assert not wrong_tap.audit(point, tol=1e-9)["ok"]


def test_strict_input_validation_and_legacy_library(monkeypatch):
    from native_grid import api

    case = read_matpower(DATA)
    point = case.solve()["point"]
    for invalid in [np.nan, np.inf, 0, -0.5]:
        with pytest.raises(ValueError):
            case.audit(point, tol=invalid)
    for col, value in [(2, np.nan), (5, -1.0), (5, np.inf), (8, -1.0), (9, np.inf)]:
        other = replace(case, branch=case.branch.copy())
        other.branch[case.branch_rows[0], col] = value
        with pytest.raises(ValueError):
            other.audit(point)
    bad = replace(case, demand=case.demand.copy())
    bad.demand[0] = np.nan
    assert not bad.audit(point)["ok"]

    original = case.export
    monkeypatch.setattr(case, "export", lambda pt: dict(original(pt), max_violation_pu=0.01))
    failed = case.solve(tol=1e-9)
    assert not failed["ok"] and failed["point"] is None and failed["output"] is None

    class Legacy:
        @staticmethod
        def ng_abi_features():
            return 0x7F

    monkeypatch.setattr(api, "get_library", Legacy)
    with pytest.raises(RuntimeError, match="rebuild native-grid"):
        case.audit(point)


@pytest.mark.parametrize("fail", ["normalized", "inequality"])
def test_failed_crosscheck_is_never_exported(fail, monkeypatch):
    from native_grid import api

    case = read_matpower(DATA)
    original = api.audit_ac_opf
    checks = []

    def damaged(*args, **kwargs):
        out = original(*args, **kwargs)
        if fail == "normalized" and kwargs.get("_pi") is None and kwargs.get("tol") == 1e-7:
            checks.append("matrix")
            return dict(out, ok=False)
        if fail == "inequality" and kwargs.get("_pi") is not None:
            checks.append("source")
            return dict(out, kkt=0.0, ineq=2e-8, ok=True)
        return out

    monkeypatch.setattr(api, "audit_ac_opf", damaged)
    result = case.solve(tol=1e-9)
    assert checks
    assert not result["ok"] and result["output"] is None and result["point"] is None


def test_cli_preserves_successes_and_refuses_overwrite(tmp_path, capsys):
    good = tmp_path / "good.m"
    bad = tmp_path / "bad.m"
    good.write_bytes(DATA)
    bad.write_bytes(b"mpc = loadcase('other.m');")
    assert main([str(tmp_path), "--validate-only"]) == 1
    reports = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert [r["ok"] for r in reports] == [False, True]
    output = tmp_path / "solution.json"
    assert main([str(good), "--solution", str(output)]) == 0
    payload = json.loads(output.read_text())
    assert payload["gen_rows"] == [1, 2]
    assert len(payload["branch"][0]) == 17
    assert main([str(good), "--solution", str(output)]) == 1
    assert json.loads(output.read_text()) == payload


@pytest.mark.parametrize(("formulation", "extra"), [("matpower", []), ("pglib", ["--kkt-tol", "1e-9"])])
def test_export_replays_primal_dual_and_source_tables_without_optimization(
    tmp_path, capsys, monkeypatch, formulation, extra
):
    import hashlib

    from native_grid.api import OpfSolver

    src = tmp_path / "source.m"
    src.write_bytes(DATA)
    out = tmp_path / "point.json"
    args = [str(src), "--formulation", formulation, *extra]
    assert main(args + ["--solution", str(out)]) == 0
    solved = json.loads(capsys.readouterr().out)
    assert "point" not in solved
    raw = out.read_bytes()
    record = json.loads(raw)
    assert len(record["point"]["x"]) == 10  # Three slots for two active devices.
    monkeypatch.setattr(OpfSolver, "__init__", lambda *a, **k: pytest.fail("unexpected solve"))
    replay = [*args, "--verify-solution", str(out)]
    assert main(replay) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["ok"] and checked["stage"] == "verified" and "iterations" not in checked
    assert checked["solution_sha256"] == hashlib.sha256(raw).hexdigest()
    assert checked["kkt"] == solved["kkt"] and checked["objective"] == solved["objective"]
    assert out.read_bytes() == raw
    if extra:
        import runpy
        from importlib.util import find_spec

        if find_spec("gmpy2") is not None:
            bench = runpy.run_path(
                str(Path(__file__).resolve().parents[1] / "benchmarks" / "check_matpower.py")
            )
            replayed = bench["benchmark"](src, formulation, solution=out)
            assert replayed["ok"] and replayed["solution_sha256"] == checked["solution_sha256"]

    def reject(expected):
        assert main(replay) == 1
        failure = json.loads(capsys.readouterr().out)
        assert not failure["ok"] and expected in failure["error"], failure

    src.write_bytes(DATA + b"\n")
    reject("input_sha256")
    src.write_bytes(DATA)
    for mutate, error in (
        (lambda r: r.pop("point"), "replayable"),
        (lambda r: r["point"]["angle"].clear(), "angle"),
        (lambda r: r["point"]["lam_g"].__setitem__(0, True), "lam_g"),
        (lambda r: r["point"]["x"].__setitem__(0, "1"), "x"),
        (lambda r: r["point"]["lam_g"].__setitem__(0, 100000.0), "KKT"),
        (lambda r: r["point"]["lam_x"].pop(), "lam_x"),
        (lambda r: r["point"]["x"].__setitem__(0, 1.0e308), "KKT"),
        (lambda r: r["branch"][0].__setitem__(14, 1000.0), "branch"),
        (lambda r: r["gen_rows"].reverse(), "gen_rows"),
        (lambda r: r.__setitem__("objective", 0.0), "objective"),
        (lambda r: r.__setitem__("formulation", "iidm"), "formulation"),
        (lambda r: r.__setitem__("kkt_tol", 1.0), "tolerance"),
        (lambda r: r.__setitem__("kkt", -1e-20), "saved kkt"),
        (lambda r: r.__setitem__("ok", 1), "ok"),
    ):
        changed = json.loads(raw)
        mutate(changed)
        out.write_text(json.dumps(changed), encoding="utf-8")
        reject(error)
    out.write_bytes(b'{"ok":true,' + raw[1:])
    reject("duplicate")
    out.write_bytes(raw.replace(b'"baseMVA": 50.0', b'"baseMVA": NaN'))
    reject("finite")
    with pytest.raises(SystemExit):
        main([*replay, "--solution", str(out)])
    with pytest.raises(SystemExit):
        main([*replay, "--validate-only"])


def test_native_audit_rejects_mismatched_array_lengths_before_ffi():
    from native_grid.api import audit_ac_opf

    case = read_matpower(DATA)
    point = case.solve()["point"]

    def check(p=point, bounds=case.bounds, **kw):
        return audit_ac_opf(case.grid, p, case.demand, bounds, **kw)

    assert check()["ok"]
    for field in ("x", "lam_x", "lam_g", "angle"):
        with pytest.raises(ValueError, match=field):
            check(replace(point, **{field: getattr(point, field)[:-1]}))
    with pytest.raises(ValueError, match="bounds"):
        check(bounds=case.bounds[:0])
    for key in ("thermal_slacks", "voltage_slacks", "bus_pq_slacks", "hvdc_sol", "hvdc_aux"):
        with pytest.raises(ValueError, match="auxiliary"):
            check(**{key: np.zeros((1, 1))})
