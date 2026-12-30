"""Necessary physical transfer tests on a fixed IIDM topology."""

from __future__ import annotations

import numpy as np

from ._cuts import CutTree, outage_witnesses
from .api import find_bridges
from .iidm import IidmCase
from .iidm_devices import IidmStudy

_DIRECTIONS = np.exp(2j * np.pi * np.arange(32) / 32)
# sin(pi) is nonzero in floating point. A large Q interval must have
# exactly zero effect on either pure active-power projection and vice versa.
_DIRECTIONS[::8] = (1, 1j, -1, -1j)
_ROUND = 64 * np.finfo(float).eps


def _loss_bounds(case, active, lo, hi, directions):
    """Bound each closed line or transformer's series and end shunt losses.

    All voltages and series currents here are referred to terminal two.
    In line-to-line kV the current used in S = V conj(I) is sqrt(3) times
    phase kA. A tap of modulus rho divides the primary current by rho.
    """
    b = case.branches
    z = b.z[active]
    rho = np.abs(b.ratio[active])
    ends = np.column_stack((b.fr[active], b.to[active]))
    ratio = np.column_stack((rho, np.ones_like(rho)))
    vmin, vmax = lo[ends] * ratio, hi[ends] * ratio
    y = np.column_stack((b.y1[active], b.y2[active]))
    imax = np.minimum(
        np.sqrt(3.0) * case.current_limit_a[active] / (1000.0 * ratio),
        case.apparent_limit_mva[active] / vmin,
    )
    # S_from + S_to = z |I_series|² + conj(y1) |V1'|² + conj(y2) |V2|².
    # Dropping negative series projections gives an upper bound even for
    # compensated lines. End shunts may absorb or inject either component.
    projected = (z[:, None] * directions.conj()).real + _ROUND * np.abs(z[:, None])
    upper = np.zeros_like(projected)
    with np.errstate(over="ignore"):
        series = np.minimum((imax + np.abs(y) * vmax).min(axis=1), vmax.sum(axis=1) / np.abs(z))
        np.multiply(projected, series[:, None] ** 2, where=projected > 0, out=upper)
    for side in (0, 1):
        coeff = (y[:, side, None] * directions).real + _ROUND * np.abs(y[:, side, None])
        upper += np.maximum(coeff * vmin[:, side, None] ** 2, coeff * vmax[:, side, None] ** 2)
    return upper


def _net_injections(case, loads=()):
    g = case.grid
    a, b = _DIRECTIONS.real, _DIRECTIONS.imag
    pg = np.minimum(np.outer(g.pg_min, a), np.outer(g.pg_max, a))
    qg = np.minimum(np.outer(g.qg_min, b), np.outer(g.qg_max, b))
    p, q = np.split(case.demand, 2)
    net = -np.outer(p, a) - np.outer(q, b)
    np.add.at(net, g.gen_bus_idx, pg + qg)
    # Grid shunts include the exact eliminated admittance of one-ended lines.
    shunt = np.outer(g.gs_pu, a) - np.outer(g.bs_pu, b)
    net -= np.maximum(shunt * g.vm_min[:, None] ** 2, shunt * g.vm_max[:, None] ** 2)
    mag = np.abs(p) + np.abs(q) + (np.abs(g.gs_pu) + np.abs(g.bs_pu)) * g.vm_max**2
    magnitude = np.broadcast_to(mag[:, None], net.shape).copy()
    np.add.at(magnitude, g.gen_bus_idx, np.abs(pg) + np.abs(qg))
    count = 1 + np.bincount(g.gen_bus_idx, minlength=g.nb)
    for load in loads:
        # Bound each power term separately over the declared voltage box.
        # This also covers nonmonotone ZIP polynomials and signed injections.
        i = load.bus
        low = load.coefficients * (g.vm_min[i] ** 2) ** load.powers
        high = load.coefficients * (g.vm_max[i] ** 2) ** load.powers
        for weight, x, y, nom in zip((a, b), low, high, (load.nominal.real, load.nominal.imag)):
            largest = np.maximum(np.outer(x, weight), np.outer(y, weight)).sum(axis=0)
            net[i] -= (largest - nom * weight) / g.base_mva
            magnitude[i] += (abs(nom) + np.maximum(abs(x), abs(y)).sum()) / g.base_mva
        count[i] += 1
    error = _ROUND * count[:, None] * magnitude
    # Include the imported model's per-bus balance tolerance.
    net -= error + 1.0e-5
    return net * g.base_mva


def _outward(net, loss, rating):
    """Quantize bounds outwards so large subtree differences cancel exactly."""
    # No cut containing an absorption above the sum of *all* positive
    # contributions can have a positive bound. Saturate wide generator
    # boxes as well as near-shorts and unrated edges before choosing a unit.
    supply = np.maximum(0.0, net).sum(axis=0) + np.maximum(0.0, -loss).sum(axis=0)
    cap = (1.0 + _ROUND * (len(net) + len(loss) + 1)) * max(1.0, float(supply.max()))
    net = np.maximum(net, -cap)
    loss = np.minimum(loss, cap)
    rating = np.minimum(rating, cap)
    # Keep every complete sum below 2**58 units. Prefix, complement and
    # two-cut combinations fit in signed 64 bits, with room for rounding.
    total = np.abs(net).sum(axis=0) + np.abs(loss).sum(axis=0) + cap
    if not np.isfinite(total).all() or not np.isfinite(rating).all():
        raise ValueError("nonfinite transfer bounds")
    _, exponent = np.frexp(total.max())
    step = float(np.ldexp(1.0, max(-40, int(exponent) - 57)))
    return (
        np.floor(net / step).astype(np.int64),
        np.ceil(loss / step).astype(np.int64),
        np.ceil(rating / step).astype(np.int64),
        step,
    )


class _Transfers:
    def __init__(self, case):
        loads = ()
        if isinstance(case, IidmStudy):
            loads = case.loads
            case = case.nominal
        self.case = case
        g, b = case.grid, case.branches
        self.ids = ids = np.flatnonzero((b.fr >= 0) & (b.to >= 0))
        left, right = b.fr[ids], b.to[ids]
        self.tree = tree = CutTree(g.nb, left, right)
        if not np.array_equal(np.sort(tree.bridges), np.flatnonzero(find_bridges(g.nb, left, right))):
            raise ValueError("bridge classification differs from the native graph")
        self.ends = np.column_stack((left, right))
        # Orient tree edges downwards and closing chords upwards.
        self.head = (np.where(tree.is_tree, tree.descendant, tree.ancestor) == right).astype(int)
        lo, hi = case.nominal_kv * g.vm_min, case.nominal_kv * g.vm_max
        self.rating = np.minimum(
            case.apparent_limit_mva[ids], np.sqrt(3.0) * case.current_limit_a[ids] * hi[self.ends] / 1000.0
        )
        thermal = self.rating[np.arange(len(ids))[:, None], np.column_stack((self.head, 1 - self.head))]
        loss = _loss_bounds(case, ids, lo, hi, _DIRECTIONS)
        self.net, self.loss, self.caps, self.step = _outward(
            _net_injections(case, loads), loss, thermal * (1.0 + _ROUND) + 1.0e-5
        )

    def report(self, j, side, angle, value, count):
        # A balance contradiction has no surviving terminal. In this case
        # side identifies a bus of the affected connected component.
        if j is None:
            bus = side
            rating = 0.0
            fields = {}
        else:
            local = int(self.head[j]) ^ int(side)
            bus = self.ends[j, local]
            rating = float(self.rating[j, local])
            fields = {"branch": str(self.case.branches.ids[self.ids[j]]), "side": local + 1}
        floor = float(np.nextafter(float(value) * self.step, -np.inf))
        if not (np.isfinite(floor) and np.isfinite(rating)) or floor <= rating:
            raise ValueError("uncertain transfer margin")
        direction = _DIRECTIONS[angle]
        return {
            **fields,
            "bus": str(self.case.bus_ids[bus]),
            "buses": int(count),
            "projection": [float(direction.real), float(direction.imag)],
            "required_mva_lower_bound": floor,
            "capacity_mva_upper_bound": rating,
            "excess_mva_lower_bound": floor - rating,
        }


def bridge_flow_conflicts(case: IidmCase | IidmStudy) -> list[dict]:
    """Report transfers that exceed permanent physical terminal limits.

    The test uses imported generator and SVC boxes, demand, topology and
    voltage bands. It uses actual terminal ratings at *maximum* voltage,
    independent of the redispatch solver's conservative MVA approximation.
    It is a necessary test only. An empty list does not imply feasibility.
    """
    return [record for _, _, record in _bridge_conflicts(_Transfers(case))]


def _bridge_conflicts(t):
    tree = t.tree
    sub = tree.subtree_sums(t.net, t.loss)
    for j in np.sort(tree.bridges):
        v = tree.descendant[j]
        count = tree.size[v]
        # All internal losses are counted once. The connecting branch
        # itself is excluded from both sums, including its end shunts.
        for side, values, size in (
            (0, sub[v], count),
            (1, sub[0] - sub[v] + t.loss[j], t.case.grid.nb - count),
        ):
            angle = int(values.argmax())
            if values[angle] > t.caps[j, side]:
                yield v, side, t.report(j, side, angle, values[angle], size)


def _limited_bridge_areas(case: IidmStudy):
    """Yield smaller violated sides first and visit at most one network's worth of buses."""
    t = _Transfers(case)
    issues = sorted(_bridge_conflicts(t), key=lambda row: row[2]["buses"])
    if not issues:
        return
    order = np.asarray(t.tree.order)
    budget = len(order)
    position = np.empty_like(order)
    position[order] = np.arange(budget)
    for vertex, complement, report in issues:
        budget -= report["buses"]
        if budget < 0:
            break
        lo = position[vertex]
        hi = lo + t.tree.size[vertex]
        if complement:
            yield np.concatenate((order[:lo], order[hi:]))
        else:
            yield order[lo:hi]


def screen_branch_outages(case: IidmCase | IidmStudy) -> dict:
    """Find necessary power-balance or bridge-transfer failures after N-1.

    Remove both ends of each closed line or two-winding transformer in
    turn. Use unchanged loads, device boxes and permanent ratings. Return
    one separating inequality per detected outage. A topological split is
    reported separately whether or not its power balance can be disproved.
    This is not an AC feasibility certificate for the remaining outages.
    """
    t = _Transfers(case)
    ids = t.case.branches.ids[t.ids]
    # All three legs remain in the intact equations, but a transformer
    # outage removes a group, which is outside this single-edge screen.
    stars = getattr(t.case, "assumptions", {}).get("transformer_stars", {})
    excluded = {leg for star in stars.values() for leg in star["legs"]}
    count = len(ids) - len(excluded)
    found = outage_witnesses(t.tree, t.net, t.loss, t.caps)
    conflicts = []
    for i, proof in sorted(found.items()):
        if ids[i] in excluded:
            continue
        row = t.report(*proof)
        conflicts.append({"outage": str(ids[i]), "kind": "transfer" if "branch" in row else "balance", **row})
    return {
        "closed_branches": count,
        **({"excluded_three_winding_transformers": list(stars)} if stars else {}),
        "islanding": [str(ids[i]) for i in np.sort(t.tree.bridges) if ids[i] not in excluded],
        "conflicts": conflicts,
        "unresolved": count - len(conflicts),
    }
