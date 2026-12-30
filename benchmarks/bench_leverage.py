"""One grounded selected inverse versus repeated solves with the same DC model."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from native_grid import DcLodfScreener, NG_FEAT_SELECTED_INV, get_library, read_matpower


def run(case_path, repeats):
    case = read_matpower(case_path, formulation="pglib")
    grid = case.grid
    start = perf_counter()
    solver = DcLodfScreener.from_grid(grid)
    setup_ms = (perf_counter()-start)*1000
    results, times = {}, {True: [], False: []}
    for iteration in range(repeats+1):
        for reference in ((True, False) if iteration % 2 else (False, True)):
            start = perf_counter()
            out = solver.all_branch_leverage(by_solve=reference)
            elapsed = (perf_counter()-start)*1000
            if iteration:
                times[reference].append(elapsed)
            results[reference] = out
    new, old = results[False], results[True]
    error = float(np.max(np.abs(new["x_kk"]-old["x_kk"])))
    b_error = float(np.max(np.abs(new["leverage"]-old["leverage"])))
    trace_error = float(abs(new["leverage"].sum() - grid.nb + solver.stats()["n_components"]))
    status_errors = int(np.sum(new["status"] != old["status"]))
    result = dict(case=case_path.stem, buses=grid.nb, branches=grid.ne,
                  setup_ms=setup_ms, selected_ms=median(times[False]), solve_ms=median(times[True]),
                  speedup=median(times[True])/median(times[False]), x_error=error,
                  leverage_error=b_error, status_errors=status_errors, trace_error=trace_error,
                  islanding=int(np.sum(new["status"] == solver.STATUS_ISLANDING)))
    print(json.dumps(result, allow_nan=False), flush=True)
    return error < 1e-12 and b_error < 1e-12 and status_errors == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not get_library().ng_abi_features() & NG_FEAT_SELECTED_INV:
        parser.error("build the library with the native-hsl feature")
    if args.repeats < 1:
        parser.error("repeats must be positive")
    success = [run(path, args.repeats) for path in args.cases]
    raise SystemExit(0 if all(success) else 1)
