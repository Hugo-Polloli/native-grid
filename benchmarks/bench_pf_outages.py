"""Time complete AC outage screens with a common, audited OPF dispatch."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil

import pf_outage_backends as be
from native_grid import OpfPoint, PowerFlow, find_bridges, read_matpower
from pf_outage_backends import (
    LightSimBatch, MAX_STEPS, OpenLoadFlowBatch, TOL,
)


def dispatch(case, path):
    point = case.solve(tol=1.e-9)["point"]
    if point is None or not case.audit(point, tol=1.e-6)["ok"]:
        raise ValueError("the dispatch must pass the original OPF equations")
    np.savez(path, x=point.x, lam_g=point.lam_g, lam_x=point.lam_x, angle=point.angle)


def schedule(case, path):
    with np.load(path, allow_pickle=False) as data:
        point = OpfPoint(**dict(data))
    if not case.audit(point, tol=1.e-6)["ok"]:
        raise ValueError("dispatch does not match the grid")
    pf = PowerFlow(case, dispatch=point)
    n = pf.n
    ref = point.x[:n]*np.exp(1j*(point.x[n:2*n] - point.x[n + pf.slack]))
    return pf, ref


def peak_bytes():
    mem = psutil.Process().memory_info()
    if hasattr(mem, "peak_wset"):
        return mem.peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def screen(case, pf, base, args):
    g = case.grid
    tol = args.tol
    be.TOL = tol
    monitor_buses = not args.no_bus_export
    if args.backend != "native":
        if args.backend == "lightsim":
            engine = LightSimBatch(case, pf, args.threads, args.limits)
        elif args.backend == "lightsim_static":
            engine = LightSimBatch(case, pf, args.threads, args.limits, static_pivot=True)
        else:
            engine = OpenLoadFlowBatch(case, pf, args.threads, args.limits, monitor_buses=monitor_buses)
    chunk_size = args.chunk or g.ne

    status = np.empty(g.ne, dtype="U32")
    volts = np.empty((g.ne, g.nb), dtype=complex)
    sides = np.empty((g.ne, g.nb), dtype=np.int8)

    def evaluate(cuts):
        status[cuts] = "missing"
        volts[cuts] = np.nan
        sides[cuts] = 0
        if args.backend == "native":
            for start in range(0, len(cuts), chunk_size):
                chunk = cuts[start:start + chunk_size]
                rows = pf.screen(chunk, base, threads=args.threads, tol=tol,
                                 max_steps=MAX_STEPS, reactive_limits=args.limits)
                for k, row in zip(chunk, rows, strict=True):
                    status[k] = row.status
                    if row.ok:
                        volts[k], sides[k] = row.voltage, row.limited
                del rows, row
            return
        bridges = find_bridges(g.nb, g.f_idx, g.t_idx)
        status[cuts[bridges[cuts]]] = "island"
        active = cuts[~bridges[cuts]]
        for start in range(0, len(active), chunk_size):
            engine.batch(active[start:start+chunk_size], base, volts, status)

    all_cuts = np.arange(g.ne)
    evaluate(all_cuts[:32])
    times = []
    previous = None
    for _ in range(args.trials):
        start = perf_counter()
        evaluate(all_cuts)
        times.append(perf_counter()-start)
        if (status == "missing").any():
            raise RuntimeError("an outage has no result")
        if previous is not None and not np.array_equal(status, previous):
            raise RuntimeError("convergence mask changed on repeat")
        previous = status.copy()
        print(f"{args.backend} {times[-1]:.3f} s, {sum(status == 'converged')} converged", flush=True)

    peak = peak_bytes()
    backend_tag = f"{args.backend}_no_bus_export" if (args.backend == "powsybl" and not monitor_buses) else args.backend
    label = f"{backend_tag}-{args.threads}-" + ("limited" if args.limits else "fixed")
    packages = ["numpy", "scipy", "psutil"]
    if args.backend != "native":
        packages.append("pypowsybl" if args.backend == "powsybl" else "lightsim2grid")
    meta = dict(backend=backend_tag, threads=args.threads, limits=args.limits,
                monitor_buses=monitor_buses, chunk=chunk_size, tol_pu=tol, max_steps=MAX_STEPS,
                seconds=median(times), samples=times, peak_bytes=peak,
                case_sha256=hashlib.sha256(args.case.read_bytes()).hexdigest(),
                start_sha256=hashlib.sha256(base).hexdigest(),
                packages={p: version(p) for p in packages},
                counts={str(x): int(sum(status == x)) for x in np.unique(status)})
    if monitor_buses or args.backend != "powsybl":
        reported = {"side": sides} if args.backend == "native" else {}
        np.savez(args.out / f"{label}.npz", voltage=volts, status=status, **reported)
    (args.out / f"{label}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta), flush=True)


def run_worker(case, pf, base, args):
    g = case.grid
    tol = args.tol
    be.TOL = tol
    engine = None
    if args.backend == "lightsim":
        engine = LightSimBatch(case, pf, args.threads, args.limits)
    elif args.backend == "lightsim_static":
        engine = LightSimBatch(case, pf, args.threads, args.limits, static_pivot=True)
    elif args.backend == "powsybl":
        engine = OpenLoadFlowBatch(case, pf, args.threads, args.limits, monitor_buses=not args.no_bus_export)
    chunk_size = args.chunk or g.ne
    status = np.empty(g.ne, dtype="U32")
    volts = np.empty((g.ne, g.nb), dtype=complex)
    sides = np.empty((g.ne, g.nb), dtype=np.int8)

    def evaluate(cuts):
        status[cuts] = "missing"
        volts[cuts] = np.nan
        sides[cuts] = 0
        if args.backend == "native":
            for start in range(0, len(cuts), chunk_size):
                chunk = cuts[start:start + chunk_size]
                rows = pf.screen(chunk, base, threads=args.threads, tol=tol,
                                 max_steps=MAX_STEPS, reactive_limits=args.limits)
                for k, row in zip(chunk, rows, strict=True):
                    status[k] = row.status
                    if row.ok:
                        volts[k], sides[k] = row.voltage, row.limited
                del rows, row
            return
        bridges = find_bridges(g.nb, g.f_idx, g.t_idx)
        status[cuts[bridges[cuts]]] = "island"
        active = cuts[~bridges[cuts]]
        for start in range(0, len(active), chunk_size):
            engine.batch(active[start:start + chunk_size], base, volts, status)

    all_cuts = np.arange(g.ne)
    evaluate(all_cuts[:32])
    print("READY", flush=True)
    previous = None
    for line in sys.stdin:
        cmd = line.strip().split()
        if not cmd:
            continue
        if cmd[0] == "go":
            t0 = perf_counter()
            evaluate(all_cuts)
            dt = perf_counter() - t0
            if (status == "missing").any():
                raise RuntimeError("an outage has no result")
            if previous is not None and not np.array_equal(status, previous):
                raise RuntimeError("convergence mask changed on repeat")
            previous = status.copy()
            print(f"T {dt:.9f} {peak_bytes()} {int((status == 'converged').sum())} {int((status == 'island').sum())}", flush=True)
        elif cmd[0] == "save":
            stem = Path(cmd[1])
            reported = {"side": sides} if args.backend == "native" else {}
            np.savez(stem.with_suffix(".npz"), voltage=volts, status=status, **reported)
            counts = {str(x): int(sum(status == x)) for x in np.unique(status)}
            print("SAVED " + json.dumps(dict(peak_bytes=peak_bytes(), counts=counts,
                                             start_sha256=hashlib.sha256(base).hexdigest())), flush=True)
        elif cmd[0] == "quit":
            break


def run_interleaved(args):
    """Run paired interleaved rounds across persistent native and LightSim2Grid workers."""
    backends = ["native", "lightsim", "lightsim_static"]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    procs = {}

    def ask(proc, msg=None):
        if msg is not None:
            proc.stdin.write(msg + "\n")
            proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("interleaved worker exited unexpectedly")
            head = line.split(None, 1)[0]
            if head in ("READY", "T", "SAVED"):
                return line.strip()

    for backend in backends:
        cmd = [sys.executable, "-u", __file__, str(args.case), str(args.out), backend,
               "--worker", "--threads", str(args.threads), "--chunk", str(args.chunk),
               "--tol", str(args.tol)]
        if args.limits:
            cmd.append("--limits")
        procs[backend] = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          text=True, env=env)
        ask(procs[backend])

    # One full untimed warm-up screen per worker.
    for backend in backends:
        ask(procs[backend], "go")

    samples = {b: [] for b in backends}
    for r in range(args.trials):
        order = backends[r % len(backends):] + backends[:r % len(backends)]
        if (r // len(backends)) % 2:
            order = order[::-1]
        for backend in order:
            parts = ask(procs[backend], "go").split()
            samples[backend].append(float(parts[1]))

    mode = "limited" if args.limits else "fixed"
    case_sha = hashlib.sha256(args.case.read_bytes()).hexdigest()
    paired = {}
    for comp in ("lightsim", "lightsim_static"):
        ratios = [ls / ng for ls, ng in zip(samples[comp], samples["native"], strict=True)]
        paired[comp] = (median(ratios), sum(x > 1.0 for x in ratios), len(ratios))

    for backend in backends:
        label = f"{backend}-{args.threads}-{mode}"
        saved = json.loads(ask(procs[backend], f"save {args.out / label}").split(" ", 1)[1])
        procs[backend].stdin.write("quit\n")
        procs[backend].stdin.flush()
        procs[backend].stdin.close()
        procs[backend].wait()
        packages = ["numpy", "scipy", "psutil"]
        if backend != "native":
            packages.append("lightsim2grid")
        meta = dict(
            backend=backend, threads=args.threads, limits=args.limits,
            interleaved=True, chunk=args.chunk or 0, tol_pu=args.tol, max_steps=MAX_STEPS,
            seconds=median(samples[backend]), samples=samples[backend],
            peak_bytes=saved["peak_bytes"], case_sha256=case_sha,
            start_sha256=saved["start_sha256"],
            packages={p: version(p) for p in packages},
            counts=saved["counts"],
        )
        if backend in paired:
            med_r, wins, rounds = paired[backend]
            meta["paired_ratio_lightsim_over_native"] = med_r
            meta["native_wins"] = wins
            meta["rounds"] = rounds
        else:
            med_r, wins, rounds = paired["lightsim"]
            meta["paired_ratio_lightsim_over_native"] = med_r
            meta["paired_ratio_lightsim_static_over_native"] = paired["lightsim_static"][0]
            meta["native_wins"] = wins
            meta["native_wins_static"] = paired["lightsim_static"][1]
            meta["rounds"] = rounds
        (args.out / f"{label}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"{label}: med={meta['seconds']:.3f}s min={min(samples[backend]):.3f}s "
              f"max={max(samples[backend]):.3f}s peak={saved['peak_bytes']/2**20:.1f} MiB", flush=True)
    for comp, (med_r, wins, rounds) in paired.items():
        print(f"paired {comp}/native median={med_r:.3f}, native faster in {wins}/{rounds} rounds", flush=True)


def compare_all(args):
    """Keep process peaks independent. Run each configuration sequentially."""
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    worker = [sys.executable, "-u", __file__, args.case, args.out]
    for limits in (False, True):
        for threads in sorted({1, args.threads}):
            for backend in ("native", "lightsim", "powsybl"):
                cmd = [*worker, backend, "--trials", str(args.trials),
                       "--threads", str(threads), "--chunk", str(args.chunk)]
                if limits:
                    cmd.append("--limits")
                subprocess.run(cmd, check=True, env=env)
    checker = Path(__file__).with_name("check_pf_outages.py")
    subprocess.run([sys.executable, checker, args.case, args.out], check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("backend", choices=["all", "dispatch", "interleaved", "native", "powsybl", "lightsim", "lightsim_static"])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=0, help="cap batch size, default one batch")
    parser.add_argument("--limits", action="store_true")
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--no-bus-export", action="store_true",
                        help="skip OpenLoadFlow post-contingency bus-row export")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.threads, args.trials) < 1 or args.chunk < 0 or not np.isfinite(args.tol) or args.tol <= 0:
        parser.error("give positive thread, trial and tolerance values and a nonnegative batch size")
    if args.backend == "all" and args.out.exists() and any(args.out.iterdir()):
        parser.error("use an empty directory for a new comparison")
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "dispatch.npz"
    if args.backend == "interleaved":
        if not path.exists():
            case = read_matpower(args.case, formulation="pglib")
            dispatch(case, path)
        run_interleaved(args)
        return
    case = read_matpower(args.case, formulation="pglib")
    if args.backend in ("all", "dispatch"):
        dispatch(case, path)
        if args.backend == "all":
            compare_all(args)
        return
    if args.worker:
        run_worker(case, *schedule(case, path), args)
        return
    screen(case, *schedule(case, path), args)


if __name__ == "__main__":
    main()
