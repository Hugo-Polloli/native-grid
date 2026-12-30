# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Recompute hard AC optimality conditions with 128-bit MPFR / MPC arithmetic.

The reference uses the parsed source records, complex voltage phasors,
the reference bus and the model's objective scaling. It never uses the
solver's admittance matrix, derivatives, branch flows or residuals.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import gmpy2 as gm
import numpy as np
from native_grid.api import audit_ac_opf
from native_grid.solution import verify_solution

from native_grid import read_matpower


def _real(x):
    return x if isinstance(x, gm.mpfr) else gm.mpfr(float(x))


def _complex(a, b):
    return gm.mpc(_real(a), _real(b))


def _fb(gap, multiplier):
    if not gm.is_finite(gap):
        if gap == gm.mpfr("inf"):
            return abs(multiplier)
        raise ValueError("invalid bound")
    total = gap + multiplier
    norm = gm.sqrt(gap * gap + multiplier * multiplier)
    if total > 0:
        return abs(2 * gap * multiplier / (total + norm))
    return abs(total - norm)


def _bounds(x, lo, hi, dual):
    lo, hi = _real(lo), _real(hi)
    if hi - lo <= 1e-9:
        return abs(x - lo), False
    return max(_fb(x - lo, max(-dual, 0)), _fb(hi - x, max(dual, 0))), True


def _slots(case, base):
    """Derive costs and slot bounds from the active MATPOWER generator rows."""
    zero = gm.mpfr(0)
    for k in case.gen_rows:
        unit = case.gen[k]
        bid = case.gencost[k]
        count = int(bid[3])
        low, high = map(_real, (unit[9], unit[8]))
        qlo, qhi = (_real(v) / base for v in (unit[4], unit[3]))
        if bid[0] == 2:
            coefficients = [zero] * (3 - count) + list(map(_real, bid[4 : 4 + count]))
            yield k, low / base, high / base, qlo, qhi, coefficients
            continue
        prices = list(map(_real, bid[5 : 4 + 2 * count : 2]))
        knots = list(map(_real, bid[4 : 4 + 2 * count : 2]))
        cuts = [low, *(x for x in knots if low < x < high), high]
        for position, (left, right) in enumerate(itertools.pairwise(cuts)):
            segment = min(max(sum(x <= left for x in knots) - 1, 0), count - 2)
            price = (prices[segment + 1] - prices[segment]) / (knots[segment + 1] - knots[segment])
            if position == 0:
                yield (
                    k,
                    left / base,
                    right / base,
                    qlo,
                    qhi,
                    (zero, price, prices[segment] - price * knots[segment]),
                )
            else:
                yield k, zero, (right - left) / base, zero, zero, (zero, price, zero)


def check_point(case, point):
    """Return norms for a full primal-dual point. Only used for verification."""
    with gm.context(precision=128):
        return _check(case, point)


def _check(case, point):
    g = case.grid
    n, m, ng = g.nb, g.ne, g.ng
    nr = int(g.has_rate_mask.sum())
    for arr, length in (
        (point.x, 2 * (n + ng)),
        (point.lam_x, 2 * (n + ng)),
        (point.lam_g, 2 * (n + nr)),
        (point.angle, m),
    ):
        if np.shape(arr) != (length,) or not np.isfinite(arr).all():
            raise ValueError("missing or nonfinite point")
    vm, va, pg, qg = [list(map(_real, x)) for x in np.split(point.x, [n, 2 * n, 2 * n + ng])]
    mv, ma, mp, mq = [list(map(_real, x)) for x in np.split(point.lam_x, [n, 2 * n, 2 * n + ng])]
    lp, lq, mu = [list(map(_real, x)) for x in np.split(point.lam_g, [n, 2 * n])]
    if min(vm) <= 0:
        raise ValueError("nonpositive voltage")
    base = _real(g.base_mva)
    v = [u * gm.exp(gm.mpc(0, angle)) for u, angle in zip(vm, va)]
    lag = [gm.mpc(-p, q) for p, q in zip(lp, lq)]
    dv, da = mv.copy(), ma.copy()
    balance = []
    idx = {}
    boxes = flows = angles = ineq = gen_error = cost = gm.mpfr(0)
    for i, row in enumerate(case.bus[case.bus_rows]):
        idx[int(row[0])] = i
        shunt = v[i] * ((_complex(row[4], row[5]) / base) * v[i]).conjugate()
        balance.append(-_complex(row[2], row[3]) / base - shunt)
        dv[i] += 2 * (lag[i] * shunt).real / vm[i]
        lower, upper = row[12], row[11]
        err, _ = _bounds(vm[i], lower, upper, mv[i])
        ineq = max(ineq, _real(lower) - vm[i], vm[i] - _real(upper))
        boxes = max(boxes, err, abs(ma[i]) if g.non_slack_mask[i] else abs(va[i]))

    for j, (owner, slot) in enumerate(zip(case.slot_owner, _slots(case, base), strict=True)):
        k, pmin, pmax, qmin, qmax, (c2, c1, c0) = slot
        i = idx[int(case.gen[k, 0])]
        if i != g.gen_bus_idx[j] or k != case.gen_rows[owner]:
            raise ValueError("generator mapping mismatch")
        balance[i] += gm.mpc(pg[j], qg[j])
        mw = pg[j] * base
        cost += (c2 * mw + c1) * mw + c0
        grad = (2 * c2 * mw + c1) * base / _real(g.cost_scale)
        for value, lo, hi, dual, derivative in (
            (pg[j], pmin, pmax, mp[j], lp[i] + grad),
            (qg[j], qmin, qmax, mq[j], lq[i]),
        ):
            err, free = _bounds(value, lo, hi, dual)
            ineq = max(ineq, _real(lo) - value, value - _real(hi))
            boxes = max(boxes, err)
            if free:
                gen_error = max(gen_error, abs(dual + derivative))

    k = 0
    degrees = gm.const_pi() / 180
    for e, row in enumerate(case.branch[case.branch_rows]):
        f, t = idx[int(row[0])], idx[int(row[1])]
        rate = _real(row[5]) / base
        if (f, t, rate > 0) != (g.f_idx[e], g.t_idx[e], g.has_rate_mask[e]):
            raise ValueError("branch mapping mismatch")
        if rate > 0:
            mf, mt = mu[k], mu[nr + k]
            k += 1
        else:
            mf = mt = gm.mpfr(0)
        gamma = _real(point.angle[e])
        da[f] += gamma
        da[t] -= gamma
        a, b = row[11:13]
        off = (a == 0.0 and b == 0.0) or (a <= -360.0 and b >= 360.0)
        lo = gm.mpfr("-inf") if off or a < -360 else _real(a) * degrees
        hi = gm.mpfr("inf") if off or b > 360 else _real(b) * degrees
        left = va[f] - va[t] - lo
        right = hi - va[f] + va[t]
        angles = max(angles, _fb(left, max(-gamma, 0)), _fb(right, max(gamma, 0)))
        ineq = max(ineq, -left, -right)
        series = 1 / _complex(row[2], row[3])
        diagonal = series + _complex(0, row[4]) / 2
        ratio = _real(row[8]) if row[8] else gm.mpfr(1)
        tap = ratio * gm.exp(gm.mpc(0, _real(row[9]) * degrees))
        for i, j, z, y0, y1 in (
            (f, t, mf, diagonal / (ratio * ratio), -series / tap.conjugate()),
            (t, f, mt, diagonal, -series / tap),
        ):
            s = v[i] * (y0 * v[i] + y1 * v[j]).conjugate()
            cross = v[i] * (y1 * v[j]).conjugate()
            balance[i] -= s
            w = lag[i] + 2 * z * s.conjugate()
            dv[i] += (w * (2 * s - cross)).real / vm[i]
            dv[j] += (w * cross).real / vm[j]
            da[i] -= (w * cross).imag
            da[j] += (w * cross).imag
            if rate > 0:
                flows = max(flows, _fb(rate**2 - s.real**2 - s.imag**2, z), -z)
                ineq = max(ineq, abs(s) - rate)

    pf = max(max(abs(x.real), abs(x.imag)) for x in balance)
    v_error = max((abs(dv[i]) for i in range(n) if g.vm_max[i] - g.vm_min[i] > 1e-9), default=0)
    a_error = max((abs(da[i]) for i in range(n) if g.non_slack_mask[i]), default=0)
    metrics = {
        "balance": pf,
        "stationarity": max(gen_error, v_error, a_error),
        "box": boxes,
        "thermal": flows,
        "angle": angles,
        "inequality": ineq,
    }
    metrics.update(residual=max(metrics.values()), objective=cost)
    out = {k: float(x) for k, x in metrics.items()}
    if not all(np.isfinite(x) for x in out.values()):
        raise ArithmeticError("nonfinite reference calculation")
    return out


def benchmark(path, formulation, *, solution=None):
    tol = 1e-9
    raw = path.read_bytes()
    record = {
        "case": str(path),
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "formulation": formulation,
        "precision_bits": 128,
        "tol": tol,
        "ok": False,
    }
    try:
        case = read_matpower(raw, formulation=formulation)
        if solution is None:
            result = case.solve(tol=tol)
            if not result["ok"]:
                return dict(record, error=result.get("reason", "no accepted dispatch"))
            point = result["point"]
            output = result["output"]
        else:
            expected = dict(record, buses=case.grid.nb, generators=len(case.gen_rows), branches=case.grid.ne)
            output, point = verify_solution(solution, case, expected)
            record["solution_sha256"] = output["solution_sha256"]
        source = case.audit(point, tol=tol)
        normalized = audit_ac_opf(case.grid, point, case.demand, case.bounds, tol=1.0e-7)
        reference = check_point(case, point)
        objective = output["objective"]
        ok = (
            source["ok"]
            and normalized["ok"]
            and output["max_violation_pu"] < 1e-5
            and reference["residual"] < tol
            and abs(objective - reference["objective"]) <= 1e-9 * max(1.0, abs(objective))
        )
        point_hash = hashlib.sha256()
        for array in (point.x, point.lam_x, point.lam_g, point.angle):
            point_hash.update(np.asarray(array, dtype="<f8").tobytes())
        record.update(
            ok=bool(ok),
            rust_kkt=source["kkt"],
            normalized_kkt=normalized["kkt"],
            objective=objective,
            max_violation_pu=output["max_violation_pu"],
            reference=reference,
            point_sha256=point_hash.hexdigest(),
            max_mismatch_mva=output["max_mismatch_mva"],
        )
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        record["error"] = str(exc)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--formulation", choices=["pglib", "matpower"], default="pglib")
    parser.add_argument("--verify-solution", type=Path, help="replay an exported point in place of solving")
    args = parser.parse_args()
    if args.verify_solution and (len(args.cases) != 1 or args.cases[0].is_dir()):
        parser.error("--verify-solution requires one source file")
    passed = True
    for target in args.cases:
        files = sorted(target.rglob("*.m")) if target.is_dir() else [target]
        if not files:
            parser.error(f"no MATPOWER files in {target}")
        for path in files:
            try:
                result = benchmark(path, args.formulation, solution=args.verify_solution)
            except OSError as exc:
                result = {"case": str(path), "ok": False, "error": str(exc)}
            print(json.dumps(result, allow_nan=False), flush=True)
            passed = passed and result["ok"]
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
