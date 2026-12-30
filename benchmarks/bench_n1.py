"""Warm N-1 latency on the first 64 non-bridges, with per-outage parity checks."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
from native_grid import BatchN1Solver, audit_ac_opf, ffi, find_bridges, load_matpower


def run(path, repeats):
    grid, bounds, demand = load_matpower(path)
    batch = BatchN1Solver(grid, bounds, n_threads=8)
    base = batch.solve_base(demand)
    if not base["ok"]:
        raise RuntimeError(f"Base solve failed on {path}")
    cuts = np.flatnonzero(~find_bridges(grid.nb, grid.f_idx, grid.t_idx))[:64]
    results = {}
    reference = None
    for name in ("SCALAR", "SIMD4", "SIMD8", "AUTO"):
        mode = getattr(batch, "MODE_" + name)
        warm = batch.solve_n1(demand, base, cuts, mode=mode, return_solutions=True)
        passed = warm["ok"]
        if reference is None:
            reference = passed.copy()
        np.testing.assert_array_equal(passed, reference)
        for i in np.flatnonzero(passed):
            g, b, point = batch.unpack_contingency_point(warm, int(i), int(cuts[i]))
            if not audit_ac_opf(g, point, demand, b)["ok"]:
                raise RuntimeError(f"{path} {name} audit failed on cut {cuts[i]}")
        samples = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            result = batch.solve_n1(demand, base, cuts, mode=mode, return_solutions=False)
            samples.append((time.perf_counter_ns() - start) / 1e6)
            np.testing.assert_array_equal(result["ok"], reference)
        results[name] = dict(median_ms=statistics.median(samples), samples_ms=samples)
    return dict(
        case=path.name,
        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        binary_sha256=hashlib.sha256(ffi.find_library_path().read_bytes()).hexdigest(),
        outages=len(cuts),
        converged=int(reference.sum()),
        failed_cuts=cuts[~reference].tolist(),
        modes=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    for path in args.cases:
        print(json.dumps(run(path, args.repeats), allow_nan=False), flush=True)
