"""Solve and independently check PGLib power flows at fixed schedules.

Run from native_grid with PYTHONPATH=python. The default fixes generator
dispatch and controlled voltages from an audited OPF point. Raw MATPOWER
schedules and perturbed starts are separate, explicitly labelled runs.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from native_grid import OpfPoint, PowerFlow, read_matpower
from check_power_flow import audit


def run_case(path, points, modes, tol):
    case = read_matpower(path, formulation="pglib")
    n = case.grid.nb
    metadata = dict(case=path.stem, sha256=sha256(path.read_bytes()).hexdigest(), n=n)
    point = None
    if any(mode != "raw" for mode in modes):
        if points is None:
            point = case.solve(tol=1e-9)["point"]
            if point is None:
                raise ValueError(f"{path.name} has no verified dispatch")
        else:
            with np.load(points / (path.stem + ".npz"), allow_pickle=False) as archive:
                point = OpfPoint(**{k: archive[k] for k in ("x", "lam_x", "lam_g", "angle")})
            if not case.audit(point, tol=1e-6)["ok"]:
                raise ValueError(f"{path.name} dispatch failed the original pi-model KKT check")
    for mode in modes:
        pf = PowerFlow(case, dispatch=None if mode == "raw" else point)
        reference = None
        if mode != "raw":
            va = point.x[n:2*n]
            reference = point.x[:n] * np.exp(1j * (va - va[pf.slack]))
        initial = None
        if mode == "flat":
            initial = np.ones(n)
        elif mode == "perturbed":
            # A common phase is arbitrary. Keep the slack at zero.
            delta = np.arange(n) - pf.slack
            initial = reference * (1. + 1.e-4 * np.sin(delta)) * np.exp(1.e-4j * np.sin(2. * delta))
        start = perf_counter()
        sol = pf.solve(initial=initial, tol=tol, reactive_limits=mode == "limits")
        ms = 1000 * (perf_counter() - start)
        row = dict(metadata, mode=mode, slack=int(case.bus[case.bus_rows[pf.slack], 0]),
                   ms=ms, steps=sol.iterations, status=sol.status, ok=False)
        if np.isfinite(sol.mismatch):
            row["solver_residual"] = sol.mismatch
        if sol.ok:
            report = audit(case, sol.voltage, pf.p_spec, sol.q_spec, sol.kinds, pf.vm_set,
                           orig_kinds=pf.kinds, va_ref=np.zeros(n))
            row.update(mismatch=report["mismatch"], q_violation=report["q_limit_residual"],
                       switched=report["pv_to_pq_count"])
            row["ok"] = bool(report["mismatch"] < 1e-9 and
                             (mode != "limits" or report["q_limit_residual"] < 1e-9))
            if reference is not None:
                row["phasor_distance"] = float(np.max(np.abs(sol.voltage-reference)))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--points", type=Path, help="directory of saved OPF point arrays")
    parser.add_argument("--modes", nargs="+", default=["dispatch"],
                        choices=["dispatch", "limits", "raw", "flat", "perturbed"])
    parser.add_argument("--tol", type=float, default=1e-10)
    args = parser.parse_args()
    passed = True
    for root in args.cases:
        files = sorted(root.rglob("pglib_opf_case*.m")) if root.is_dir() else [root]
        if not files:
            parser.error(f"no MATPOWER files under {root}")
        for path in files:
            for row in run_case(path, args.points, args.modes, args.tol):
                print(json.dumps(row, allow_nan=False), flush=True)
                passed &= row["ok"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
