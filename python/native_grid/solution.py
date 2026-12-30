# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Replay source-order AC solutions from disk without starting an optimizer."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .api import OpfPoint, audit_ac_opf


def write_solution(path, payload, point):
    """Retain the individual OPF slots and multipliers lost in a source-order export."""
    record = dict(
        payload,
        point={
            "version": 1,
            "x": point.x.tolist(),
            "lam_x": point.lam_x.tolist(),
            "lam_g": point.lam_g.tolist(),
            "angle": point.angle.tolist(),
        },
    )
    encoded = json.dumps(record, allow_nan=False, ensure_ascii=True)
    with Path(path).open("x", encoding="utf-8") as file:
        file.write(encoded + "\n")


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("solution requires finite real numbers")
    return float(value)


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate solution key {key!r}")
        result[key] = value
    return result


def _equal(row, key, expected):
    def canonical(v):
        return json.dumps(v, allow_nan=False, sort_keys=True)

    if key not in row or canonical(row[key]) != canonical(expected):
        raise ValueError(f"solution does not match the imported {key}")


def _array(values, shape, key):
    # A mixed array containing a boolean or numeric string must not be
    # accepted by NumPy's automatic conversion to the other entries' type.
    a = np.asarray(values, dtype=object)
    if a.shape != shape or any(type(x) not in (int, float) for x in a.flat):
        raise ValueError(f"invalid solution array {key}")
    numeric = a.astype(np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError(f"nonfinite solution array {key}")
    return numeric


def _check(row, key, expected, *, atol=1e-9):
    expected = np.asarray(expected)
    if np.iscomplexobj(expected):
        expected = np.stack((expected.real, expected.imag), axis=-1)
    actual = _array(row.get(key), expected.shape, key)
    if not np.isfinite(expected).all() or not np.allclose(actual, expected, atol=atol, rtol=5e-13):
        raise ValueError(f"recomputed {key} disagrees with solution")


def _point(row, grid):
    data = row.get("point")
    if not isinstance(data, dict) or not data:
        raise ValueError("solution lacks a replayable primal-dual point")
    _equal(data, "version", 1)
    fields = OpfPoint.vector_lengths(grid)
    if set(data) != {"version", *fields}:
        raise ValueError("incomplete or unexpected solution point fields")
    point = OpfPoint(**{key: _array(data[key], (size,), key) for key, size in fields.items()})
    if np.any(point.x[: grid.nb] <= 0):
        raise ValueError("invalid bus voltage")
    return point


def _require_kkt(audit, tol):
    if not (audit["ok"] and audit["kkt"] < tol and audit["ineq"] < tol):
        raise ValueError("primal-dual point failed the KKT or inequality checks")


def _residual(row, key, computed, tol):
    if not 0 <= _number(row.get(key)) < tol:
        raise ValueError(f"saved {key} is outside the requested tolerance")
    _check(row, key, computed, atol=min(1e-12, 1e-3 * tol))


def _matpower(case, point, row, requested_tol):
    recorded = _number(row.get("kkt_tol", 1e-7))
    if not 0 < recorded <= 1e-7 or (requested_tol is not None and requested_tol != recorded):
        raise ValueError("MATPOWER KKT tolerance mismatch")
    matrix = audit_ac_opf(case.grid, point, case.demand, case.bounds, tol=1e-7)
    _require_kkt(matrix, 1e-7)
    audit = matrix
    result = {"kkt_tol": recorded}
    if recorded < 1e-7:
        _equal(row, "kkt_model", "matpower_pi")
        _residual(row, "normalized_kkt", matrix["kkt"], 1e-7)
        audit = case.audit(point, tol=recorded)
        _require_kkt(audit, recorded)
        result.update(kkt_model="matpower_pi", normalized_kkt=matrix["kkt"])
    elif "kkt_model" in row or "normalized_kkt" in row:
        raise ValueError("unexpected MATPOWER KKT model")
    out = case.export(point)
    if not case.accepts(out, audit):
        raise ValueError("point failed MATPOWER source-unit checks")
    _equal(row, "labels", case.labels)
    for name in ("bus", "gen", "branch"):
        _equal(row, name + "_rows", getattr(case, name + "_rows").tolist())
        _check(row, name, out[name])
    for key in ("objective", "branch_losses_mw", "max_mismatch_mva", "max_violation_pu"):
        _check(row, key, out[key])
        result[key] = out[key]
    return audit, result


def _iidm(study, point, row):
    fraction = _number(row.get("current_floor_fraction", 0))
    result = {}
    if "current_floor_fraction" in row:
        if study.nominal.terminal_limits is not None:
            raise ValueError("unexpected voltage restriction with per-terminal limits")
        if fraction not in (0.25, 0.50, 0.75):
            raise ValueError("invalid current-aware voltage interval")
        branch = study.nominal.branches
        closed = (branch.fr >= 0) & (branch.to >= 0)
        if not np.isfinite(study.nominal.current_limit_a[closed]).any():
            raise ValueError("current-aware voltage interval requires a rated closed branch")
        study = study._restricted(fraction)
        result["current_floor_fraction"] = fraction
    c = study.nominal
    g = c.grid
    # Rebuild the nonlinear load tangent at the saved voltages, then
    # evaluate the actual load powers independently of that tangent.
    vm = point.x[: g.nb]
    model = study._at(vm, tangent=True) if study.loads else c
    fixed = study._at(vm, tangent=False) if study.loads else c
    audit = audit_ac_opf(
        model.grid, point, model.demand, model.bounds, tol=1e-7, terminal_limits=model.terminal_limits
    )
    _require_kkt(audit, 1e-7)
    ok, out = fixed.checked_output(point, audit, tol=1e-7)
    if not ok:
        raise ValueError("point failed source-unit checks")
    _equal(row, "bus_ids", c.bus_ids.tolist())
    _equal(row, "generator_ids", c.generator_ids.tolist())
    _equal(row, "branch_ids", c.branches.ids.tolist())
    for key in ("voltage_kv", "generation_mva", "branch_mva", "branch_current_a"):
        _check(row, key, out[key])
    powers = row.get("voltage_load_mva")
    if not isinstance(powers, dict) or set(powers) != {load.name for load in study.loads}:
        raise ValueError("solution voltage-dependent load identifiers differ")
    for load in study.loads:
        _check(powers, load.name, load.value_and_slope(vm[load.bus] ** 2)[0])
    for key in (
        "squared_redispatch_mw2",
        "max_mismatch_mva",
        "max_svc_excess_mvar",
        "max_current_excess_a",
        "max_apparent_excess_mva",
        "max_active_excess_mw",
        "max_voltage_excess_pu",
    ):
        _check(row, key, out[key])
        result[key] = out[key]
    return audit, result


def _read_point_record(raw):
    try:
        row = json.loads(raw, object_pairs_hook=_unique, parse_constant=_number)
    except RecursionError as exc:
        raise ValueError("invalid nested solution") from exc
    if not isinstance(row, dict) or not row:
        raise ValueError("solution must be a JSON object")
    return row


def verify_solution(path, case, report, *, requested_tol=None):
    """Validate the saved physical dispatch and its first-order conditions.

    The caller imports the model with its chosen options. The solution
    supplies neither the input path nor the engineering assumptions.
    Timing, iteration logs and optional contingency studies are out of scope.
    """
    raw = path if isinstance(path, bytes) else Path(path).read_bytes()
    row = _read_point_record(raw)
    for key in (
        "formulation",
        "input_sha256",
        "buses",
        "generators",
        "branches",
        "terminal_pairs",
        "control_svcs",
        "assumptions",
        "physical_buses",
        "voltage_dependent_loads",
    ):
        if key in report:
            _equal(row, key, report[key])
        elif key in row:
            raise ValueError(f"unexpected solution metadata {key}")
    _equal(row, "stage", "solved")
    _equal(row, "ok", True)
    iidm = report["formulation"] in ("iidm", "raw33")
    if iidm and requested_tol is not None:
        raise ValueError("custom KKT tolerance is unavailable for IIDM and RAW 33")
    grid = case.nominal.grid if iidm else case.grid
    _equal(row, "baseMVA", grid.base_mva)
    point = _point(row, grid)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if iidm:
            audit, result = _iidm(case, point, row)
        else:
            audit, result = _matpower(case, point, row, requested_tol)
    _residual(row, "kkt", audit["kkt"], result.get("kkt_tol", 1e-7))
    result.update(
        ok=True, stage="verified", kkt=audit["kkt"], solution_sha256=hashlib.sha256(raw).hexdigest()
    )
    return result, point
