"""Measure a full nodal and line sensitivity evaluation at a hard AC optimum."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from native_grid import OpfSolver, OtsAnalyzer, load_matpower


def run(path, repeats):
    grid, bounds, demand = load_matpower(path)
    base = OpfSolver(grid, bounds).solve(demand, tol=1e-8)
    if not base["ok"]:
        raise RuntimeError(f"{path.stem} failed hard AC verification")
    point = base["point"]
    ots = OtsAnalyzer(grid)
    first = ots.first_order_sensitivity(point)
    samples = []
    for i in range(repeats + 1):
        start = perf_counter()
        report = ots.second_order_sensitivity(point, demand, bounds)
        if i:
            samples.append(1000 * (perf_counter() - start))
    error = np.nanmax(np.abs(first["g_adm"] - report["g_adm"]))
    if not error < 1e-6 or np.any(report["is_bridge"][report["ranking"]]):
        raise RuntimeError(f"{path.stem} failed gradient or bridge check")
    return dict(
        case=path.stem, kkt=report["kkt"], dimension=report["dimension"],
        median_ms=median(samples), gradient_error=float(error),
        price_count=int(np.isfinite(report["d_lmp_d_p"]).sum()),
        voltage_count=int(np.isfinite(report["d_vm_d_q"]).sum()),
        curvature_count=int(np.isfinite(report["curvature"]).sum()),
        active_thermal=report["active_thermal"], active_angles=report["active_angles"],
        candidates=len(report["ranking"]), samples_ms=samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    for case in args.cases:
        print(json.dumps(run(case, args.repeats), allow_nan=False), flush=True)
