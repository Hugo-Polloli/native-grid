# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Independent NumPy complex-polar AC power-flow physics checker for MATPOWER cases.

Reconstructs static bus shunts, separate branch terminal flows, bus injections,
and power-flow residuals directly from the original MATPOWER tables on
``MatpowerCase`` (``bus``, ``gen``, ``branch``, ``bus_rows``, ``gen_rows``,
``branch_rows``, and ``baseMVA``). Never reads precomputed admittance matrices
or branch flows from ``case.grid``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from native_grid import MatpowerCase, read_matpower


def _wrap_rad(angle: np.ndarray) -> np.ndarray:
    """Wrap angles to [-pi, pi] while preserving full precision near zero."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def _complex_vector(values: Any, length: int, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.shape != (length,) or arr.dtype.kind not in "iufc":
        raise ValueError(f"{name} must be a 1D numeric array of length {length}")
    out = np.asarray(arr, dtype=np.complex128)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains nonfinite values")
    return out


def _real_vector(values: Any, length: int, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.shape != (length,) or arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a 1D real array of length {length}")
    out = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains nonfinite values")
    return out


def _kinds_vector(values: Any, length: int, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.shape != (length,) or arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a 1D integer array of length {length}")
    if arr.dtype.kind == "f":
        if not np.isfinite(arr).all() or np.any(arr != np.floor(arr)):
            raise ValueError(f"{name} must contain integer MATPOWER bus types")
    out = arr.astype(np.int64, copy=False)
    if not np.isin(out, (1, 2, 3)).all():
        raise ValueError(f"{name} must contain only MATPOWER bus types 1 (PQ), 2 (PV), or 3 (slack)")
    if not np.any(out == 3):
        raise ValueError(f"{name} must include at least one slack bus (type 3)")
    return out


def _outage_mask(outage: Any, ne: int) -> np.ndarray:
    mask = np.zeros(ne, dtype=bool)
    if outage is None:
        return mask
    if isinstance(outage, (bool, np.bool_)):
        raise ValueError("outage must be an internal branch index, index sequence, or boolean mask")
    if isinstance(outage, (int, np.integer)):
        idx = int(outage)
        if not 0 <= idx < ne:
            raise ValueError(f"outage branch index {idx} out of range [0, {ne})")
        mask[idx] = True
        return mask
    if isinstance(outage, (set, frozenset)):
        items = list(outage)
    else:
        arr = np.asarray(outage)
        if arr.ndim == 1 and arr.dtype == np.bool_:
            if arr.shape != (ne,):
                raise ValueError(f"boolean outage mask must have shape ({ne},), got {arr.shape}")
            return arr.copy()
        if arr.ndim == 0 and arr.dtype.kind in "iu":
            idx = int(arr.item())
            if not 0 <= idx < ne:
                raise ValueError(f"outage branch index {idx} out of range [0, {ne})")
            mask[idx] = True
            return mask
        if arr.ndim != 1:
            raise ValueError("outage must be a branch index, 1D index sequence, or 1D boolean mask")
        items = outage
    for item in items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"invalid outage branch index {item!r}")
        idx = int(item)
        if not 0 <= idx < ne:
            raise ValueError(f"outage branch index {idx} out of range [0, {ne})")
        mask[idx] = True
    return mask


def _active_bus_table(case: MatpowerCase) -> tuple[np.ndarray, dict[int, int], float]:
    base = float(case.grid.base_mva)
    if not np.isfinite(base) or base <= 0.0:
        raise ValueError("baseMVA must be positive and finite")
    bus_rows = np.asarray(case.bus_rows, dtype=np.int64)
    if bus_rows.ndim != 1 or bus_rows.size == 0:
        raise ValueError("case has no active buses")
    buses = np.asarray(case.bus[bus_rows], dtype=np.float64)
    if np.any(buses[:, 1] == 4.0):
        raise ValueError("isolated bus (type 4) present in case.bus_rows")
    ext_ids = buses[:, 0]
    if not np.isfinite(ext_ids).all() or np.any(ext_ids != np.floor(ext_ids)):
        raise ValueError("invalid external bus numbers in case.bus")
    ext_to_int = {int(bus_id): i for i, bus_id in enumerate(ext_ids)}
    if len(ext_to_int) != len(buses):
        raise ValueError("duplicate active bus numbers in case.bus")
    return buses, ext_to_int, base


def bus_q_limits(case: MatpowerCase) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate per-bus reactive capability [qmin, qmax] (pu) over in-service generators."""
    buses, ext_to_int, base = _active_bus_table(case)
    nb = len(buses)
    qmin = np.zeros(nb, dtype=np.float64)
    qmax = np.zeros(nb, dtype=np.float64)
    has_gen = np.zeros(nb, dtype=bool)
    gen_rows = np.asarray(case.gen_rows, dtype=np.int64)
    if gen_rows.size == 0:
        return qmin, qmax, has_gen
    gens = np.asarray(case.gen[gen_rows], dtype=np.float64)
    online = gens[:, 7] > 0.0
    if not np.any(online):
        return qmin, qmax, has_gen
    g_on = gens[online]
    if not np.isfinite(g_on[:, [0, 3, 4]]).all():
        raise ValueError("nonfinite generator reactive limits in case.gen")
    if np.any(g_on[:, 4] > g_on[:, 3]):
        raise ValueError("inverted generator reactive limits (Qmin > Qmax)")
    try:
        gbus = np.array([ext_to_int[int(b)] for b in g_on[:, 0]], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"generator references non-active bus {int(exc.args[0])}") from None
    np.add.at(qmin, gbus, g_on[:, 4] / base)
    np.add.at(qmax, gbus, g_on[:, 3] / base)
    has_gen[gbus] = True
    return qmin, qmax, has_gen


def pf_spec_from_case(case: MatpowerCase) -> dict[str, np.ndarray]:
    """Extract standard MATPOWER power-flow inputs (pu, internal bus order) from raw tables."""
    buses, ext_to_int, base = _active_bus_table(case)
    nb = len(buses)
    p_spec = -buses[:, 2] / base
    q_spec = -buses[:, 3] / base
    vm_set = buses[:, 7].copy()
    va_ref = np.deg2rad(buses[:, 8])
    qmin, qmax, has_gen = bus_q_limits(case)

    gen_rows = np.asarray(case.gen_rows, dtype=np.int64)
    if gen_rows.size > 0:
        gens = np.asarray(case.gen[gen_rows], dtype=np.float64)
        g_on = gens[gens[:, 7] > 0.0]
        if len(g_on) > 0:
            gbus = np.array([ext_to_int[int(b)] for b in g_on[:, 0]], dtype=np.int64)
            np.add.at(p_spec, gbus, g_on[:, 1] / base)
            np.add.at(q_spec, gbus, g_on[:, 2] / base)
            # MATPOWER runpf overrides bus Vm setpoint with online generator Vg on PV/slack buses.
            for bus_idx, vg in zip(gbus, g_on[:, 5], strict=True):
                if buses[bus_idx, 1] in (2.0, 3.0) and vg > 0.0:
                    vm_set[bus_idx] = vg

    kinds = buses[:, 1].astype(np.int64)
    # MATPOWER bustypes.m demotes PV buses without any in-service generator to PQ.
    kinds[(kinds == 2) & (~has_gen)] = 1
    return {
        "p_spec": p_spec,
        "q_spec": q_spec,
        "kinds": kinds,
        "vm_set": vm_set,
        "va_ref": va_ref,
        "qmin": qmin,
        "qmax": qmax,
        "has_gen": has_gen,
    }


def injections(
    case: MatpowerCase,
    voltage: np.ndarray,
    outage: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independently compute complex per-unit bus injections and branch terminal flows.

    Reconstructs static bus shunts ``|V|^2 * (Gs - j*Bs) / baseMVA`` and MATPOWER
    pi-branch terminal flows ``(s_from, s_to)`` from raw ``r, x, b, tap, shift``
    columns on ``case.branch[case.branch_rows]``. Inactive branches (``BR_STATUS == 0``)
    and any branch in ``outage`` contribute zero flow and zero bus injection.

    Parameters
    ----------
    case:
        Parsed ``MatpowerCase`` from ``native_grid.read_matpower``.
    voltage:
        1D ``complex128`` bus voltage phasors in internal bus order (``case.bus_rows``).
    outage:
        Optional internal branch index, sequence/set of branch indices, or boolean mask
        of length ``len(case.branch_rows)`` to take out of service.

    Returns
    -------
    (s_bus, s_from, s_to):
        Complex128 per-unit arrays of shapes ``(nb,)``, ``(ne,)``, ``(ne,)``.
    """
    buses, ext_to_int, base = _active_bus_table(case)
    nb = len(buses)
    v = _complex_vector(voltage, nb, "voltage")

    gs, bs = buses[:, 4], buses[:, 5]
    if not (np.isfinite(gs).all() and np.isfinite(bs).all()):
        raise ValueError("nonfinite bus shunt parameters in case.bus")
    vm2 = v.real * v.real + v.imag * v.imag
    s_bus = vm2 * ((gs - 1j * bs) / base)

    branch_rows = np.asarray(case.branch_rows, dtype=np.int64)
    ne = len(branch_rows)
    outaged = _outage_mask(outage, ne)
    s_from = np.zeros(ne, dtype=np.complex128)
    s_to = np.zeros(ne, dtype=np.complex128)
    if ne == 0:
        return s_bus, s_from, s_to

    lines = np.asarray(case.branch[branch_rows], dtype=np.float64)
    status = lines[:, 10]
    if not np.isin(status, (0.0, 1.0)).all():
        raise ValueError("invalid branch status in case.branch")
    active = (status == 1.0) & (~outaged)
    if not np.any(active):
        return s_bus, s_from, s_to

    act_lines = lines[active]
    r, x, b = act_lines[:, 2], act_lines[:, 3], act_lines[:, 4]
    raw_tap, raw_shift = act_lines[:, 8], act_lines[:, 9]
    if not np.isfinite(act_lines[:, [0, 1, 2, 3, 4, 8, 9]]).all():
        raise ValueError("nonfinite branch parameters on active branch")
    if np.any(raw_tap < 0.0):
        raise ValueError("negative transformer tap ratio on active branch")
    if np.any((r == 0.0) & (x == 0.0)):
        raise ValueError("zero series impedance on active branch")

    try:
        f_idx = np.array([ext_to_int[int(bus_id)] for bus_id in act_lines[:, 0]], dtype=np.int64)
        t_idx = np.array([ext_to_int[int(bus_id)] for bus_id in act_lines[:, 1]], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"active branch references non-active bus {int(exc.args[0])}") from None

    # Ideal tap a = ratio * exp(j * shift_rad) on the 'from' terminal, pi-section inside.
    ratio = np.where(raw_tap == 0.0, 1.0, raw_tap)
    shift_rad = np.deg2rad(raw_shift)
    tap = ratio * (np.cos(shift_rad) + 1j * np.sin(shift_rad))

    vf_int = v[f_idx] / tap
    vt = v[t_idx]
    i_series = (vf_int - vt) / (r + 1j * x)
    half_b = 0.5 * b

    # S_from = V_f * I_f^* = V_f' * (I_series + j*(b/2)*V_f')^*
    # S_to   = V_t * I_t^* = V_t  * (-I_series + j*(b/2)*V_t)^*
    vf_int_sq = vf_int.real * vf_int.real + vf_int.imag * vf_int.imag
    vt_sq = vt.real * vt.real + vt.imag * vt.imag
    sf_act = vf_int * np.conj(i_series) - 1j * half_b * vf_int_sq
    st_act = vt * np.conj(-i_series) - 1j * half_b * vt_sq

    s_from[active] = sf_act
    s_to[active] = st_act
    np.add.at(s_bus, f_idx, sf_act)
    np.add.at(s_bus, t_idx, st_act)

    if not (np.isfinite(s_bus).all() and np.isfinite(s_from).all() and np.isfinite(s_to).all()):
        raise ArithmeticError("nonfinite power-flow injection or branch flow")
    return s_bus, s_from, s_to


def audit(
    case: MatpowerCase,
    voltage: np.ndarray,
    p_spec: np.ndarray,
    q_spec: np.ndarray,
    kinds: np.ndarray,
    vm_set: np.ndarray,
    outage: Any = None,
    *,
    va_ref: np.ndarray | float | None = None,
    orig_kinds: np.ndarray | None = None,
    q_limits: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, float | int]:
    """Compute independent max-abs AC power-flow residuals and PV->PQ limit checks.

    Parameters
    ----------
    case:
        Parsed ``MatpowerCase`` from ``native_grid.read_matpower``.
    voltage:
        1D ``complex128`` bus voltage phasors in internal bus order.
    p_spec, q_spec:
        Net scheduled active and reactive injections ``(Pg - Pd)``, ``(Qg - Qd)`` per bus (pu).
    kinds:
        Final MATPOWER bus types per internal bus: ``1=PQ, 2=PV, 3=slack``.
    vm_set:
        Voltage magnitude setpoints (pu) for PV and slack buses.
    outage:
        Optional branch outage specification forwarded to ``injections``.
    va_ref:
        Optional reference angle(s) in radians for slack bus(es). When provided, its max abs
        wrapped angular error is included in ``va_mismatch`` and ``mismatch``.
    orig_kinds:
        Optional pre-switching bus types for auditing PV->PQ switching. Defaults to the raw
        MATPOWER bus types with generator-less PV buses demoted to PQ.
    q_limits:
        Optional ``(qmin_pu, qmax_pu)`` bus reactive generation bounds. Defaults to the sum
        of in-service generator ``[Qmin, Qmax] / baseMVA`` from ``case.gen[case.gen_rows]``.

    Returns
    -------
    dict
        Max absolute residuals including ``'mismatch'`` (max of P, Q, |V|, and optional slack
        angle residual), separate component residuals, slack diagnostics, PV->PQ reactive-limit
        residuals, and global complex power conservation error.
    """
    buses, _, base = _active_bus_table(case)
    nb = len(buses)
    v = _complex_vector(voltage, nb, "voltage")
    p_sp = _real_vector(p_spec, nb, "p_spec")
    q_sp = _real_vector(q_spec, nb, "q_spec")
    k_arr = _kinds_vector(kinds, nb, "kinds")
    vm_sp = _real_vector(vm_set, nb, "vm_set")

    pq = k_arr == 1
    pv = k_arr == 2
    slack = k_arr == 3
    p_ctrl = pq | pv
    v_ctrl = pv | slack
    if np.any(vm_sp[v_ctrl] < 0.0):
        raise ValueError("vm_set must be nonnegative on PV and slack buses")

    s_bus, s_from, s_to = injections(case, v, outage=outage)
    vm = np.abs(v)
    va = np.angle(v)

    p_mismatch = float(np.max(np.abs(s_bus.real[p_ctrl] - p_sp[p_ctrl]), initial=0.0))
    q_mismatch = float(np.max(np.abs(s_bus.imag[pq] - q_sp[pq]), initial=0.0))
    vm_mismatch = float(np.max(np.abs(vm[v_ctrl] - vm_sp[v_ctrl]), initial=0.0))

    slack_angle_zero = float(np.max(np.abs(_wrap_rad(va[slack])), initial=0.0))
    slack_angle_case = float(
        np.max(np.abs(_wrap_rad(va[slack] - np.deg2rad(buses[slack, 8]))), initial=0.0)
    )
    if va_ref is not None:
        if np.ndim(va_ref) == 0:
            ref_val = float(va_ref)
            if not np.isfinite(ref_val):
                raise ValueError("va_ref must be finite")
            va_mismatch = float(np.max(np.abs(_wrap_rad(va[slack] - ref_val)), initial=0.0))
        else:
            ref_arr = _real_vector(va_ref, nb, "va_ref")
            va_mismatch = float(np.max(np.abs(_wrap_rad(va[slack] - ref_arr[slack])), initial=0.0))
    else:
        va_mismatch = 0.0

    mismatch = max(p_mismatch, q_mismatch, vm_mismatch, va_mismatch)

    # Reactive limits and PV -> PQ switching checks.
    if q_limits is None:
        qmin_pu, qmax_pu, has_gen = bus_q_limits(case)
    else:
        qmin_pu = _real_vector(q_limits[0], nb, "q_limits[0]")
        qmax_pu = _real_vector(q_limits[1], nb, "q_limits[1]")
        if np.any(qmin_pu > qmax_pu):
            raise ValueError("inverted bus reactive limits (qmin > qmax)")
        has_gen = np.ones(nb, dtype=bool)

    if orig_kinds is None:
        orig_k = buses[:, 1].astype(np.int64)
        orig_k[(orig_k == 2) & (~has_gen)] = 1
    else:
        orig_k = _kinds_vector(orig_kinds, nb, "orig_kinds")

    qd_pu = buses[:, 3] / base
    qg_calc = s_bus.imag + qd_pu
    qg_spec = q_sp + qd_pu

    pv_q_excess = np.maximum(0.0, np.maximum(qmin_pu[pv] - qg_calc[pv], qg_calc[pv] - qmax_pu[pv]))
    pv_q_limit = float(np.max(pv_q_excess, initial=0.0))

    switched = (orig_k == 2) & pq
    if np.any(switched):
        d_hi = np.abs(qg_spec[switched] - qmax_pu[switched])
        d_lo = np.abs(qg_spec[switched] - qmin_pu[switched])
        pv_to_pq_clamp = float(np.max(np.minimum(d_hi, d_lo), initial=0.0))
        has_band = qmax_pu[switched] > qmin_pu[switched]
        at_hi = (d_hi <= d_lo) & has_band
        at_lo = (d_lo < d_hi) & has_band
        vm_sw = vm[switched]
        vm_set_sw = vm_sp[switched]
        vm_sign_err = np.zeros(vm_sw.shape, dtype=np.float64)
        # At Qmax, the unit ran out of reactive support so |V| <= vm_set; at Qmin, |V| >= vm_set.
        vm_sign_err[at_hi] = np.maximum(0.0, vm_sw[at_hi] - vm_set_sw[at_hi])
        vm_sign_err[at_lo] = np.maximum(0.0, vm_set_sw[at_lo] - vm_sw[at_lo])
        pv_to_pq_vm_sign = float(np.max(vm_sign_err, initial=0.0))
    else:
        pv_to_pq_clamp = 0.0
        pv_to_pq_vm_sign = 0.0

    q_limit_residual = max(pv_q_limit, pv_to_pq_clamp, pv_to_pq_vm_sign)

    vm2 = v.real * v.real + v.imag * v.imag
    s_shunt = vm2 * ((buses[:, 4] - 1j * buses[:, 5]) / base)
    conservation = float(abs(np.sum(s_bus) - np.sum(s_shunt) - np.sum(s_from + s_to)))

    out: dict[str, float | int] = {
        "mismatch": mismatch,
        "p_mismatch": p_mismatch,
        "q_mismatch": q_mismatch,
        "vm_mismatch": vm_mismatch,
        "va_mismatch": va_mismatch,
        "slack_angle_zero": slack_angle_zero,
        "slack_angle_case": slack_angle_case,
        "pv_q_limit": pv_q_limit,
        "pv_to_pq_clamp": pv_to_pq_clamp,
        "pv_to_pq_vm_sign": pv_to_pq_vm_sign,
        "q_limit_residual": q_limit_residual,
        "conservation": conservation,
        "pv_to_pq_count": int(np.sum(switched)),
        "slack_p_pu": float(np.sum(s_bus.real[slack])),
        "slack_q_pu": float(np.sum(s_bus.imag[slack])),
    }
    if not all(np.isfinite(val) for val in out.values()):
        raise ArithmeticError("nonfinite power-flow audit metric")
    return out


def _audit_opf_case(path: Path, formulation: str, tol: float) -> dict[str, Any]:
    case = read_matpower(path, formulation=formulation)
    res = case.solve(tol=tol)
    if not res["ok"]:
        return {"case": str(path), "ok": False, "error": res.get("reason", "OPF solve failed")}
    g = case.grid
    vm, va, pg, qg = np.split(res["point"].x, [g.nb, 2 * g.nb, 2 * g.nb + g.ng])
    voltage = vm * np.exp(1j * va)
    spec = pf_spec_from_case(case)
    p_spec = -case.bus[case.bus_rows, 2] / g.base_mva
    q_spec = -case.bus[case.bus_rows, 3] / g.base_mva
    _, ext_to_int, _ = _active_bus_table(case)
    gbus = np.array([ext_to_int[int(b)] for b in case.gen[case.gen_rows, 0]], dtype=np.int64)
    np.add.at(p_spec, gbus[case.slot_owner], pg)
    np.add.at(q_spec, gbus[case.slot_owner], qg)
    metrics = audit(case, voltage, p_spec, q_spec, spec["kinds"], vm, va_ref=0.0)
    return {
        "case": str(path),
        "ok": bool(metrics["mismatch"] < tol and metrics["pv_q_limit"] < tol),
        "audit": metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--formulation", choices=["pglib", "matpower"], default="pglib")
    parser.add_argument("--tol", type=float, default=1e-9)
    args = parser.parse_args()
    passed = True
    for path in args.cases:
        row = _audit_opf_case(path, args.formulation, args.tol)
        print(json.dumps(row, allow_nan=False), flush=True)
        passed = passed and row["ok"]
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
