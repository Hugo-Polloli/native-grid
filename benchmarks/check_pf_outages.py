"""Compare outage masks and reconstruct both power-flow terminals from MATPOWER."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from bench_pf_outages import schedule
from check_power_flow import injections
from native_grid import read_matpower
from pf_outage_backends import TOL


def disconnected(g):
    """Remove one original circuit at a time, retaining all its parallel neighbors."""
    keep = np.ones(g.ne, dtype=bool)
    result = np.zeros(g.ne, dtype=bool)
    for k in range(g.ne):
        keep[k] = False
        edges = g.f_idx[keep], g.t_idx[keep]
        graph = coo_matrix((np.ones(g.ne-1), edges), shape=(g.nb, g.nb))
        result[k] = connected_components(graph, directed=False, return_labels=False) != 1
        keep[k] = True
    return result


def active_limits(pf, v, s):
    """Infer a controller state from each external solution, without a reference mask."""
    pv = pf.kinds == 2
    delta = abs(v) - pf.vm_set
    q = s.imag
    # Compare complementarity residuals. Prefer PV at a weakly binding limit.
    free = np.maximum(abs(delta), np.maximum(q-pf.q_max, pf.q_min-q))
    upper = np.maximum(abs(q-pf.q_max), delta)
    lower = np.maximum(abs(q-pf.q_min), -delta)
    side = np.zeros(pf.n, dtype=np.int8)
    side[pv & (lower < free) & (lower < upper)] = -1
    side[pv & (upper < free) & (upper <= lower)] = 1
    side[pv & (free <= TOL)] = 0
    side[pv & (pf.q_min == pf.q_max)] = 1
    return side


def error(pf, v, s, side, limits):
    pv = pf.kinds == 2
    pq = pf.kinds == 1
    free = pv & (side == 0)
    limited = side != 0
    if np.any(limited & ~pv) or not np.isin(side, (-1, 0, 1)).all():
        raise ValueError("invalid active set")
    if not limits and limited.any():
        raise ValueError("unexpected PV to PQ switch")
    regulated = free | (pf.kinds == 3)
    magnitude = np.abs(v) - pf.vm_set
    residuals = [abs(v[pf.slack] - pf.vm_set[pf.slack]),
                 np.max(abs((s.real-pf.p_spec)[pf.kinds != 3]), initial=0.),
                 np.max(abs((s.imag-pf.q_spec)[pq]), initial=0.),
                 np.max(abs(magnitude[regulated]), initial=0.)]
    if limits:
        fixed = pf.q_min == pf.q_max
        bound = np.where(side > 0, pf.q_max, pf.q_min)
        residuals.extend([np.max(abs((s.imag-bound)[limited]), initial=0.),
                          np.max((side*magnitude)[limited & ~fixed], initial=0.),
                          np.max((s.imag-pf.q_max)[free], initial=0.),
                          np.max((pf.q_min-s.imag)[free], initial=0.)])
    return max(residuals)


def read_run(path, sha, start, islands):
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta["case_sha256"] != sha or meta["start_sha256"] != start:
        raise ValueError(f"{path.stem} has a different schedule or case")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        status, v = data["status"], data["voltage"]
        sides = data["side"] if meta["backend"] == "native" else np.zeros(v.shape, dtype=np.int8)
    ok = status == "converged"
    if not np.array_equal(status == "island", islands):
        raise ValueError(f"{path.stem} has an incorrect island mask")
    if not np.isin(status, ("converged", "island", "no convergence", "linear failure",
                            "reactive limits", "nonfinite result")).all():
        raise ValueError(f"{path.stem} reported an API error")
    if not np.isfinite(v[ok]).all():
        raise ValueError(f"{path.stem} has missing voltages")
    return dict(name=path.stem, ok=ok, v=v, side=sides, status=status, meta=meta, max_error=0.)


def check_group(case, pf, base, paths, sha, islands, out, mode):
    start = hashlib.sha256(base).hexdigest()
    voltage_paths = []
    status_only_metas = []
    for p in paths:
        meta = json.loads(p.read_text(encoding="utf-8"))
        if meta.get("monitor_buses", True):
            voltage_paths.append(p)
        else:
            if meta["case_sha256"] != sha or meta["start_sha256"] != start:
                raise ValueError(f"{p.stem} has a different schedule or case")
            status_only_metas.append(meta)
    data = [read_run(p, sha, start, islands) for p in voltage_paths]
    if any(record["meta"]["limits"] != (mode == "limited") for record in data):
        raise ValueError("inconsistent reactive limit settings")
    labels = [r["name"] for r in data]
    pairs = list(itertools.combinations(range(len(data)), 2))
    stats = {}
    for a, b in pairs:
        ra, rb = data[a], data[b]
        stats[a, b] = dict(first=labels[a], second=labels[b],
                           common=int(sum(ra["ok"] & rb["ok"])),
                           different_mask=case.branch_rows[ra["ok"] != rb["ok"]].tolist(),
                           different_q_sets=0, max_dv=0., max_dS_mva=0.)
    with (out / f"{mode}-cuts.csv").open("w", newline="", encoding="utf-8") as f:
        csvout = csv.writer(f)
        csvout.writerow(["branch_row", "from_bus", "to_bus", *labels, "worst_mismatch_pu",
                          "max_dv_pu", "max_dS_mva"])
        for k, row in enumerate(case.branch_rows):
            flows, mismatch = {}, 0.
            for i, record in enumerate(data):
                if not record["ok"][k]:
                    continue
                v = record["v"][k]
                s, sf, st = injections(case, v, outage=k)
                if not np.isfinite(s).all() or not np.isfinite(sf).all() or not np.isfinite(st).all():
                    raise ValueError(f"{labels[i]} row {row} has nonfinite power")
                if record["meta"]["limits"] and record["meta"]["backend"] != "native":
                    record["side"][k] = active_limits(pf, v, s)
                r = error(pf, v, s, record["side"][k], record["meta"]["limits"])
                if not r < 1.e-9:
                    raise ValueError(f"{labels[i]} row {row} has AC residual {r}")
                record["max_error"] = max(record["max_error"], r)
                mismatch = max(mismatch, r)
                flows[i] = np.stack((sf, st))
            worst_v, worst_s = 0., 0.
            for a, b in pairs:
                if a not in flows or b not in flows:
                    continue
                ra, rb, pair = data[a], data[b], stats[a, b]
                dv = float(np.max(abs(ra["v"][k] - rb["v"][k])))
                ds = float(np.max(abs(flows[a]-flows[b]))*case.grid.base_mva)
                if not np.array_equal(ra["side"][k], rb["side"][k]):
                    pair["different_q_sets"] += 1
                pair["max_dv"] = max(pair["max_dv"], dv)
                pair["max_dS_mva"] = max(pair["max_dS_mva"], ds)
                worst_v, worst_s = max(worst_v, dv), max(worst_s, ds)
            ends = case.branch[row, :2].astype(int)
            csvout.writerow([row, *ends, *(r["status"][k] for r in data),
                             mismatch if flows else "", worst_v if len(flows) > 1 else "",
                             worst_s if len(flows) > 1 else ""])
    summary = []
    for r in data:
        m = r["meta"]
        summary.append(dict(name=r["name"], seconds=m["seconds"], peak_mib=m["peak_bytes"]/2**20,
                            counts=m["counts"], worst_pu=r["max_error"],
                            failed=case.branch_rows[~(r["ok"] | islands)].tolist()))
    report = dict(solvers=summary, pairs=list(stats.values()))
    (out / f"{mode}-check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    for i, record in enumerate(data):
        m = record["meta"]
        differences = [stats[p] for p in pairs if i in p]
        yield dict(mode=mode, backend=m["backend"], threads=m["threads"], trials=len(m["samples"]),
                   median_s=round(m["seconds"], 6), min_s=round(min(m["samples"]), 6),
                   max_s=round(max(m["samples"]), 6), peak_MiB=round(m["peak_bytes"]/2**20, 2),
                   paired_ratio_ls_over_ng=(f'{m["paired_ratio_lightsim_over_native"]:.4f}'
                                            if "paired_ratio_lightsim_over_native" in m else ""),
                   native_wins=(f'{m["native_wins"]}/{m["rounds"]}'
                                if "native_wins" in m else ""),
                   converged=int(record["ok"].sum()), islanded=int(islands.sum()),
                   failed=int((~(record["ok"] | islands)).sum()), max_mismatch_pu=f'{record["max_error"]:.6g}',
                   max_dv_pu=f'{max((p["max_dv"] for p in differences), default=0.):.6g}',
                   max_dS_MVA=f'{max((p["max_dS_mva"] for p in differences), default=0.):.6g}',
                   mask_differences=max((len(p["different_mask"]) for p in differences), default=0),
                   q_set_differences=max((p["different_q_sets"] for p in differences), default=0))
    for m in status_only_metas:
        counts = m["counts"]
        yield dict(mode=mode, backend=m["backend"], threads=m["threads"], trials=len(m["samples"]),
                   median_s=round(m["seconds"], 6), min_s=round(min(m["samples"]), 6),
                   max_s=round(max(m["samples"]), 6), peak_MiB=round(m["peak_bytes"]/2**20, 2),
                   paired_ratio_ls_over_ng="", native_wins="",
                   converged=int(counts.get("converged", 0)), islanded=int(counts.get("island", 0)),
                   failed=int(counts.get("no convergence", 0)), max_mismatch_pu="",
                   max_dv_pu="", max_dS_MVA="", mask_differences="", q_set_differences="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    case = read_matpower(args.case, formulation="pglib")
    pf, base = schedule(case, args.out / "dispatch.npz")
    sha = hashlib.sha256(args.case.read_bytes()).hexdigest()
    islands = disconnected(case.grid)
    rows = []
    for mode in ("fixed", "limited"):
        paths = sorted(args.out.glob(f"*-{mode}.json"))
        if paths:
            rows.extend(check_group(case, pf, base, paths, sha, islands, args.out, mode))
    if not rows:
        parser.error("no outage results in this directory")
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
