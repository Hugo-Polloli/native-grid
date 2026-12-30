# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Check infeasibility witnesses for an imported static IIDM branch-flow model.

The optional LP only suggests weights. The decimal checker uses physical
parameters directly and does not consult the LP, its matrix, or its status.
"""

from __future__ import annotations

import math
from decimal import Context, Decimal, localcontext

import numpy as np


def _d(value):
    return Decimal.from_float(float(value))


def _weights(roster, values, n):
    if not isinstance(values, dict) or len(values) > len(roster):
        raise ValueError("invalid branch-flow witness or unknown device")
    lookup = {str(name): i for i, name in enumerate(roster)}
    result = np.zeros((len(roster), n))
    for key, row in values.items():
        if (
            key not in lookup
            or not isinstance(row, (list, tuple))
            or len(row) != n
            or any(type(v) not in (int, float) or not abs(v) <= 1.0e12 for v in row)
        ):
            raise ValueError("unknown device or invalid branch-flow weight")
        result[lookup[key]] = row
    return result


def verify_branch_flow_conflict(study, weights):
    """Return a checked bound or None, even for an arbitrary choice of weights.

    Each bus has P,Q multipliers. Each closed branch has multipliers for
    voltage drop, the two squared terminal currents, and the two MW limits.
    Positive weights use lower bounds and negative ones use upper bounds.
    All units inside the inequality are per unit on the imported base.
    """
    if not isinstance(weights, dict) or set(weights) != {"buses", "branches"}:
        raise ValueError("expected bus and branch weights")
    c = study.nominal
    b = c.branches
    closed = np.flatnonzero((b.fr >= 0) & (b.to >= 0))
    bal = _weights(c.bus_ids, weights["buses"], 2)
    line = _weights(b.ids[closed], weights["branches"], 5)
    try:
        return _bound(study, closed, bal, line)
    except ArithmeticError:
        # A nonrepresentable load range or bound cannot certify a conflict.
        return None


def _bound(study, closed, bal, line):
    c = study.nominal
    g, b = c.grid, c.branches
    low_pu = g.vm_min.copy()
    if study.windings:
        # The tiny polar regularization floor has no physical meaning.
        low_pu[-len(study.windings) :] = 0.0
    with localcontext(Context(prec=70)):
        base = _d(g.base_mva)
        u = [Decimal(0)] * g.nb
        rhs = scale = mass = Decimal(0)
        terms = []
        for i in np.flatnonzero(bal.any(axis=1)):
            p, q = map(_d, bal[i])
            mass += (p * p + q * q).sqrt()
            terms.extend([-p * _d(c.demand[i]), -q * _d(c.demand[i + g.nb])])
            u[i] += p * _d(g.gs_pu[i]) - q * _d(g.bs_pu[i])
        for k in np.flatnonzero(bal.any(axis=1)[g.gen_bus_idx]):
            p, q = map(_d, bal[g.gen_bus_idx[k]])
            terms.extend(
                [min(p * _d(g.pg_min[k]), p * _d(g.pg_max[k])), min(q * _d(g.qg_min[k]), q * _d(g.qg_max[k]))]
            )
        # Each signed load term is monotone in squared voltage. Bounds on
        # individual terms also cover nonmonotone ZIP polynomials.
        for load in study.loads:
            i = load.bus
            for w, coefs, powers, nominal in zip(
                bal[i], load.coefficients, load.powers, (load.nominal.real, load.nominal.imag)
            ):
                if not w:
                    continue
                terms.append(_d(w) * _d(nominal) / base)
                for a, power in zip(coefs, powers):
                    terms.append(
                        -max(_d(w) * _d(a) * (_d(v) ** 2) ** _d(power) for v in (g.vm_min[i], g.vm_max[i]))
                        / base
                    )
        live = bal.any(axis=1)
        used = line.any(axis=1) | live[b.fr[closed]] | live[b.to[closed]]
        for k in np.flatnonzero(used):
            e = closed[k]
            i, j = b.fr[e], b.to[e]
            vf, vt = _d(c.nominal_kv[i]), _d(c.nominal_kv[j])
            tap = b.ratio[e]
            rho2 = (_d(tap.real) ** 2 + _d(tap.imag) ** 2) * (vf / vt) ** 2
            zb = vt * vt / base
            r, x = _d(b.z[e].real) / zb, _d(b.z[e].imag) / zb
            # s=P+jQ is sending series power and L is squared series
            # current. The weighted voltage drop identity contributes zero.
            h = _d(line[k, 0])
            u[i] += h * rho2
            u[j] -= h
            cp, cq, cl = -2 * h * r, -2 * h * x, h * (r * r + x * x)
            imax = (rho2.sqrt() * _d(g.vm_max[i]) + _d(g.vm_max[j])) / (r * r + x * x).sqrt()
            for side, bus, kv, ratio2, y in ((0, i, vf, rho2, b.y1[e]), (1, j, vt, Decimal(1), b.y2[e])):
                p, q = map(_d, bal[bus])
                a, beta = _d(y.real) * zb, _d(y.imag) * zb
                mu, nu = _d(line[k, 1 + side]), _d(line[k, 3 + side])
                low, high = _d(low_pu[bus]), _d(g.vm_max[bus])
                amps = (_d(c.current_limit_a[e, side]) * kv / (1000 * base)) ** 2 * 3
                mva = (_d(c.apparent_limit_mva[e, side]) / (base * low)) ** 2 if low else Decimal("Infinity")
                cap = min(amps, mva) / ratio2
                imax = min(imax, cap.sqrt() + (a * a + beta * beta).sqrt() * high * ratio2.sqrt())
                if nu:
                    if not math.isfinite(c.active_limit_mw[e, side]):
                        return None
                    terms.append(-abs(nu) * _d(c.active_limit_mw[e, side]) / base)
                if mu < 0:
                    if not cap.is_finite():
                        return None
                    terms.append(mu * cap)
                # With terminal series power t=s or zL-s, total power
                # is t+conj(y)W. Squared current is L+2 Re(y t)+|y|²W.
                u[bus] += ratio2 * ((p + nu) * a - q * beta + mu * (a * a + beta * beta))
                p += nu + 2 * mu * a
                q -= 2 * mu * beta
                cl += mu
                if side == 0:
                    cp += p
                    cq += q
                else:
                    cp -= p
                    cq -= q
                    cl += r * p + x * q
            # Maximize the remaining branch expression over the physical
            # disk |s| <= rho Vmax sqrt(L), 0 <= sqrt(L) <= imax.
            gamma = (cp * cp + cq * cq).sqrt() * rho2.sqrt() * _d(g.vm_max[i])
            peak = imax if cl >= 0 else min(imax, gamma / (-2 * cl))
            rhs += gamma * peak + cl * peak * peak
            scale += gamma * imax + abs(cl) * imax * imax
        for i, a in enumerate(u):
            if a:
                rhs += max(a * _d(low_pu[i]) ** 2, a * _d(g.vm_max[i]) ** 2)
                scale += abs(a) * _d(g.vm_max[i]) ** 2
        lhs = sum(terms, Decimal(0))
        guard = (1 + scale + sum(map(abs, terms), Decimal(0))) * Decimal("1e-8")
        gap = lhs - rhs - guard
        # An admissible complex nodal residual of 1e-5 pu can change the
        # weighted expression by at most 1e-5 times the sum of bus norms.
        if not gap.is_finite() or gap <= mass * Decimal("1e-5"):
            return None
        result = {
            "required_pu": float(lhs),
            "upper_bound_pu": float(rhs),
            "rounding_guard_pu": float(guard),
            "weighted_gap_pu": float(gap),
        }
        if mass:
            bound = float(base * gap / mass)
            if not math.isfinite(bound) or bound <= 0.0:
                return None
            result["nodal_mismatch_lower_bound_mva"] = math.nextafter(bound, 0.0)
        return result if all(map(math.isfinite, result.values())) else None


def _neighborhood(case, max_buses):
    g = case.grid
    if g.nb <= max_buses:
        return np.arange(g.nb)
    # Elastic results only select where to look. They impose no condition
    # on the independently verified physical inequality.
    diag = case.diagnose()
    if not diag["diagnostic_ok"]:
        return np.empty(0, dtype=int)
    out, b = diag["output"], case.branches
    severity = out["voltage_excess_pu"].copy()
    for side, terminal in enumerate((b.fr, b.to)):
        for observed, limit in (
            (out["branch_current_a"], case.current_limit_a),
            (np.abs(out["branch_mva"]), case.apparent_limit_mva),
            (np.abs(out["branch_mva"].real), case.active_limit_mw),
        ):
            valid = terminal >= 0
            np.maximum.at(severity, terminal[valid], observed[valid, side] / limit[valid, side] - 1.0)
    return np.argsort(-severity, kind="stable")[: min(max_buses, np.count_nonzero(severity > 1.0e-6))]


def _injection_boxes(study):
    c = study.nominal
    g = c.grid
    lo = -c.demand.reshape(2, -1).T.copy()
    hi = lo.copy()
    np.add.at(lo, g.gen_bus_idx, np.column_stack((g.pg_min, g.qg_min)))
    np.add.at(hi, g.gen_bus_idx, np.column_stack((g.pg_max, g.qg_max)))
    for load in study.loads:
        i = load.bus
        x = load.coefficients * (g.vm_min[i] ** 2) ** load.powers
        y = load.coefficients * (g.vm_max[i] ** 2) ** load.powers
        nominal = np.array([load.nominal.real, load.nominal.imag])
        lo[i] += (nominal - np.maximum(x, y).sum(axis=1)) / g.base_mva
        hi[i] += (nominal - np.minimum(x, y).sum(axis=1)) / g.base_mva
    return lo, hi


def _candidate(study, buses, seconds):
    """Minimize L1 bus imbalance after relaxing phase and series power."""
    import highspy as hi

    h = hi.Highs()
    if h.version() != "1.16.1":
        raise RuntimeError("branch-flow search requires highspy 1.16.1")
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    # Keep an infeasibility ray for a conflict involving only terminal
    # ratings and voltage drops, before nodal slacks can have any effect.
    h.setOptionValue("solver", "simplex")
    h.setOptionValue("presolve", "off")
    h.setOptionValue("time_limit", float(seconds))
    c = study.nominal
    g, b = c.grid, c.branches
    base = g.base_mva
    with np.errstate(over="ignore", invalid="ignore"):
        lo, up = _injection_boxes(study)
    if not (np.isfinite(lo).all() and np.isfinite(up).all()):
        return None
    active = np.zeros(g.nb, bool)
    active[buses] = True
    used = (b.fr >= 0) & (b.to >= 0) & (active[b.fr] | active[b.to])
    # External buses have voltage variables but no nodal constraints.
    vertices = np.unique(np.r_[buses, b.fr[used], b.to[used]])
    index = {v: i for i, v in enumerate(vertices)}
    lower = list(g.vm_min[vertices] ** 2)
    upper = list(g.vm_max[vertices] ** 2)
    cost = [0.0] * len(vertices)
    rows = []

    def add(key, lb, ub, terms):
        rows.append((key, lb, ub, terms))
        return terms

    nodal = {}
    for i in buses:
        for j, shunt in enumerate((g.gs_pu[i], -g.bs_pu[i])):
            k = len(cost)
            lower.extend([0.0, 0.0])
            upper.extend([math.inf, math.inf])
            cost.extend([1.0, 1.0])
            nodal[i, j] = add(
                ("buses", str(c.bus_ids[i]), j), lo[i, j], up[i, j], {index[i]: shunt, k: 1.0, k + 1: -1.0}
            )
    for e in np.flatnonzero(used):
        i, j = b.fr[e], b.to[e]
        vf, vt = c.nominal_kv[i], c.nominal_kv[j]
        rho = abs(b.ratio[e]) * vf / vt
        zb = vt**2 / base
        z = b.z[e] / zb
        P, Q, L = range(len(cost), len(cost) + 3)
        cost.extend([0.0] * 3)
        key = str(b.ids[e])
        drop = {P: -2 * z.real, Q: -2 * z.imag, L: abs(z) ** 2, index[i]: rho**2}
        drop[index[j]] = drop.get(index[j], 0.0) - 1.0
        add(("branches", key, 0), 0.0, 0.0, drop)
        imax = (rho * g.vm_max[i] + g.vm_max[j]) / abs(z)
        for side, node, ratio, y in ((0, i, rho, b.y1[e] * zb), (1, j, 1.0, b.y2[e] * zb)):
            u = index[node]
            sign = 1.0 - 2 * side
            if active[node]:
                for axis, col, delta, a in ((0, P, z.real, y.real), (1, Q, z.imag, -y.imag)):
                    row = nodal[node, axis]
                    row[u] += a * ratio**2
                    row[col] = row.get(col, 0.0) + sign
                    row[L] = row.get(L, 0.0) + side * delta
            amps = math.sqrt(3) * c.current_limit_a[e, side] * c.nominal_kv[node] / (1000 * base)
            cap = min(amps, c.apparent_limit_mva[e, side] / (base * g.vm_min[node])) / ratio
            imax = min(imax, cap + abs(y) * ratio * g.vm_max[node])
            if math.isfinite(cap):
                add(
                    ("branches", key, 1 + side),
                    0.0,
                    cap**2,
                    {
                        P: 2 * sign * y.real,
                        Q: -2 * sign * y.imag,
                        L: 1 + 2 * side * (y * z).real,
                        u: abs(y) ** 2 * ratio**2,
                    },
                )
            mw = c.active_limit_mw[e, side] / base
            if math.isfinite(mw):
                add(("branches", key, 3 + side), -mw, mw, {P: sign, L: side * z.real, u: y.real * ratio**2})
        s = imax * rho * g.vm_max[i]
        lower.extend([-s, -s, 0.0])
        upper.extend([s, s, imax**2])
    if not rows:
        return None
    ptr = [0]
    cols = []
    vals = []
    for _, _, _, terms in rows:
        for col, val in terms.items():
            if val != 0.0:
                cols.append(col)
                vals.append(val)
        ptr.append(len(cols))
    lb = [row[1] for row in rows]
    ub = [row[2] for row in rows]
    if (
        h.addVars(len(cost), lower, upper) == hi.HighsStatus.kError
        or h.changeColsCost(len(cost), np.arange(len(cost), dtype=np.int32), cost) == hi.HighsStatus.kError
        or h.addRows(len(rows), lb, ub, len(vals), ptr, cols, vals) == hi.HighsStatus.kError
        or h.run() == hi.HighsStatus.kError
    ):
        return None
    solution = h.getSolution()
    if h.getModelStatus() == hi.HighsModelStatus.kInfeasible:
        # Do not request a second solve to construct a missing ray.
        if not h.getDualRayExist()[1]:
            return None
        _, available, multipliers = h.getDualRay()
        if not available:
            return None
        scale = np.max(np.abs(multipliers), initial=0.0)
        if not math.isfinite(scale) or scale == 0.0:
            return None
        if scale > 1.0e12:
            multipliers = np.asarray(multipliers) / scale
    elif solution.dual_valid:
        multipliers = solution.row_dual
    else:
        return None
    weights = {"buses": {}, "branches": {}}
    for ((kind, name, j), _, _, _), w in zip(rows, multipliers):
        if not (math.isfinite(w) and abs(w) <= 1.0e12):
            return None
        if w:
            weights[kind].setdefault(name, [0.0] * (2 if kind == "buses" else 5))[j] = float(w)
    return weights


def branch_flow_conflict(study, *, max_buses=512, time_limit_s=5.0):
    """Search for a violated necessary condition, never a feasibility verdict.

    The LP budget applies only to HiGHS. Larger networks first use a static
    elastic solve to choose the buses. A timeout or inconclusive check can
    return None even for a physically impossible model.
    """
    if type(max_buses) is not int or max_buses < 1:
        raise ValueError("max_buses must be a positive integer")
    if type(time_limit_s) not in (int, float) or not 0 < time_limit_s < math.inf:
        raise ValueError("time_limit_s must be positive and finite")
    buses = _neighborhood(study.nominal, max_buses)
    if not len(buses):
        return None
    weights = _candidate(study, buses, time_limit_s)
    if weights is None:
        return None
    checked = verify_branch_flow_conflict(study, weights)
    if checked is None:
        return None
    return {**checked, "weights": weights}
