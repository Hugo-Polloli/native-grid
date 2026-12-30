"""Coupled preventive and corrective solves on the same non-bridge outages."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from native_grid import ArrowheadScopfSolver, find_bridges, load_matpower, make_scopf_coupling


def run(path, repeats, threads, count, cuts):
    grid, bounds, demand = load_matpower(path)
    if cuts is None:
        mask = find_bridges(grid.nb, grid.f_idx, grid.t_idx)
        cuts = np.flatnonzero(~mask)[:count].tolist()
        if len(cuts) < count:
            raise ValueError(f"{path} has fewer than {count} non-bridge lines")
    for mode in ("preventive", "corrective"):
        gens, delta = make_scopf_coupling(grid, mode=mode, ramp_frac=0.1)
        samples, setup, errors = [], [], []
        for i in range(repeats + 1):
            start = perf_counter()
            solver = ArrowheadScopfSolver(
                grid, bounds, demand, cuts, gens, delta, emerg_mult=1.0, n_threads=threads
            )
            init = (perf_counter() - start) * 1000
            result = solver.solve(max_iter=180, tol=1e-7)
            del solver
            audit = result["audit"]
            if not result["ok"] or not audit["kkt"] < 1e-6:
                raise RuntimeError(f"{path.stem} {mode} cuts={cuts} failed verification {audit}")
            if i:
                samples.append(result["wall_ms"])
                setup.append(init)
                errors.append(audit["kkt"])
        yield dict(
            case=path.stem,
            mode=mode,
            cuts=cuts,
            coupled=len(gens),
            iterations=result["iters"],
            setup_ms=median(setup),
            solve_ms=median(samples),
            max_kkt=max(errors),
            cost=audit["cost"],
            samples_ms=samples,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--cuts", type=int, nargs="+")
    args = parser.parse_args()
    if min(args.count, args.threads, args.repeats) < 1:
        parser.error("count, threads and repeats must be positive")
    for case in args.cases:
        for record in run(case, args.repeats, args.threads, args.count, args.cuts):
            print(json.dumps(record, allow_nan=False), flush=True)
