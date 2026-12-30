"""Private, offline bus-coupler trials with explicit AC checks of individual outages."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, replace
from numbers import Real
from pathlib import Path

import numpy as np

from ._cuts import CutTree
from .iidm import (
    IidmCase,
    SwitchingStudy,
    _connected_injections,
    read_iidm,
    study_switching,
)
from .iidm_diagnostics import screen_branch_outages


@dataclass
class CouplerTrial:
    breaker_id: str
    removed_conflicts: list[str] = field(default_factory=list)
    rejected: str | None = None
    squared_redispatch_mw2: float | None = None


@dataclass
class OutageTrial:
    outage: str
    case: IidmCase | None = None
    solution: dict | None = None
    rejected: str | None = None
    peak_change_mw: float | None = None
    change_limit_mw: float | None = None


@dataclass
class CouplerStudy:
    """A static counterfactual. Only successful post-outage solves count as recoveries."""

    input_sha256: str
    initial: SwitchingStudy
    case: IidmCase | None = None
    solution: dict | None = None
    initial_screen: dict | None = None
    final_screen: dict | None = None
    trials: list[CouplerTrial] = field(default_factory=list)
    checks: list[OutageTrial] = field(default_factory=list)

    @property
    def recovered(self):
        return [
            r.outage
            for r in self.checks
            if r.rejected is None and r.solution is not None and r.solution["ok"]
        ]


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_same_equipment(case, other, *, joined=None, outage=None):
    """Match live terminals to infer the bus mapping and check the whole imported model."""
    original, changed = case.branches, other.branches
    if (joined is None) == (outage is None):
        raise ValueError("specify one bus merge or one full outage")
    if (case.terminal_limits is None) != (other.terminal_limits is None):
        raise ValueError("changed terminal limit model")
    keep = np.ones(len(original.ids), dtype=bool) if outage is None else original.ids != outage
    if not np.array_equal(original.ids[keep], changed.ids) or not np.array_equal(
        case.generator_ids, other.generator_ids
    ):
        raise ValueError("changed equipment roster")
    if outage is not None and keep.all():
        raise ValueError("unknown outage")
    g, h = case.grid, other.grid
    prior = np.r_[original.fr[keep], original.to[keep], g.gen_bus_idx]
    after = np.r_[changed.fr, changed.to, h.gen_bus_idx]
    if not np.array_equal(prior < 0, after < 0):
        raise ValueError("changed an unrelated terminal")
    live = prior >= 0
    mapping = np.full(g.nb, -1, dtype=int)
    mapping[prior[live]] = after[live]
    if (
        (mapping < 0).any()
        or not np.array_equal(mapping[prior[live]], after[live])
        or len(np.unique(mapping)) != h.nb
        or h.nb != g.nb - int(joined is not None)
    ):
        raise ValueError("unintended island, split or merge")
    if joined is not None and mapping[joined[0]] != mapping[joined[1]]:
        raise ValueError("different bus sections merged")

    def same(a, b):
        if np.shape(a) != np.shape(b) or not np.allclose(a, b, rtol=1.0e-12, atol=1.0e-12):
            raise ValueError("electrical quantities changed beyond the requested topology")

    for attr in ("z", "ratio", "y1", "y2"):
        same(getattr(original, attr)[keep], getattr(changed, attr))
    for attr in ("current_limit_a", "apparent_limit_mva", "active_limit_mw"):
        same(getattr(case, attr)[keep], getattr(other, attr))
    same(g.base_mva, h.base_mva)
    same(case.nominal_kv, other.nominal_kv[mapping])
    for attr in ("pg_min", "pg_max", "qg_min", "qg_max"):
        same(getattr(g, attr), getattr(h, attr))
    for attr in ("svc_limits_siemens", "target_mw"):
        same(getattr(case, attr), getattr(other, attr))
    for a, b in [
        *zip(np.split(case.demand, 2), np.split(other.demand, 2)),
        (case.shunt_siemens, other.shunt_siemens),
    ]:
        summed = np.zeros_like(b)
        np.add.at(summed, mapping, a)
        same(summed, b)
    for lower in (True, False):
        bounds = np.full(h.nb, -np.inf if lower else np.inf)
        if lower:
            np.maximum.at(bounds, mapping, g.vm_min)
        else:
            np.minimum.at(bounds, mapping, g.vm_max)
        same(bounds, h.vm_min if lower else h.vm_max)


def _candidates(network, case, screen, seen):
    switches = network.get_switches(all_attributes=True)
    view = network.get_bus_breaker_view_buses(attributes=["bus_id"]).bus_id
    by_id = {name: i for i, name in enumerate(case.bus_ids)}
    trials = []
    for row in switches.loc[(switches.kind == "BREAKER") & switches.open & ~switches.fictitious].itertuples():
        i = by_id.get(view.get(row.bus_breaker_bus1_id))
        j = by_id.get(view.get(row.bus_breaker_bus2_id))
        if i is not None and j is not None and i != j and row.Index not in seen:
            trials.append((row.Index, (i, j)))
    if not trials or not screen["conflicts"]:
        return []
    b = case.branches
    live = (b.fr >= 0) & (b.to >= 0)
    tree = CutTree(case.grid.nb, b.fr[live], b.to[live])
    edge = {key: i for i, key in enumerate(b.ids[live])}
    # A transformer leg is a possible surviving cut even though the
    # outage roster excludes individual legs of a three-winding unit.
    bridges = set(b.ids[live][tree.bridges])
    pos = np.argsort(tree.order)
    locations = pos[np.array([pair for _, pair in trials])]
    count = np.zeros(len(trials), dtype=int)
    weight = np.zeros(len(trials))

    def inside(name, point):
        e = edge[name]
        if not tree.is_tree[e]:
            return np.zeros_like(point, dtype=bool)
        child = tree.descendant[e]
        return (point >= pos[child]) & (point < pos[child] + tree.size[child])

    for row in screen["conflicts"]:
        lost = row["outage"]
        if row["kind"] == "balance":
            if lost not in bridges:
                continue
            region = inside(lost, locations)
        else:
            survivor = row["branch"]
            if survivor in bridges:
                # The affected component is the intersection of the sides
                # containing the reported terminal, after any island split.
                start = pos[by_id[row["bus"]]]
                region = inside(survivor, locations) == inside(survivor, start)
                if lost in bridges:
                    region &= inside(lost, locations) == inside(lost, start)
            else:
                # A two-edge cut separates a difference of nested subtrees.
                region = inside(lost, locations) ^ inside(survivor, locations)
        crosses = region[:, 0] != region[:, 1]
        count += crosses
        weight[crosses] += row["excess_mva_lower_bound"]
    return [trials[i] for i in np.lexsort((-weight, -count)) if count[i]]


def _conflicts(screen):
    return {entry["outage"] for entry in screen["conflicts"]}


def _corrective_case(case, baseline, cap):
    """Intersect the active-power limits with an absolute per-generator change."""
    g = case.grid
    center = np.clip(baseline / g.base_mva, g.pg_min, g.pg_max)
    lo = np.maximum(g.pg_min, center - cap / g.base_mva)
    hi = np.minimum(g.pg_max, center + cap / g.base_mva)
    grid = replace(g, pg_min=lo, pg_max=hi, free_pg_mask=hi > lo)
    return replace(case, grid=grid)


def _check_outage(post, intact, solution, cap, steps, tol, max_steps):
    # Equipment and generation order have already been checked on the
    # unrestricted model. Only active limits can change in a corrective solve.
    base = solution["output"]
    baseline = base["generation_mva"].real
    case = post.case
    aligned = np.array_equal(case.bus_ids, intact.bus_ids)

    def attempt(limit, warm=None):
        target = case if limit is None else _corrective_case(case, baseline, limit)
        points = [] if warm is None else [warm]
        if limit is not None and aligned:
            points.append(base)
        points.append(None)
        for start in points:
            model = (
                target
                if start is None
                else replace(
                    target,
                    source_voltage_kv=start["voltage_kv"],
                    source_generation_mva=start["generation_mva"],
                )
            )
            result = model.solve(tol=tol, max_steps=max_steps)
            if not result["ok"]:
                continue
            move = float(np.max(np.abs(result["output"]["generation_mva"].real - baseline), initial=0.0))
            if not math.isfinite(move) or (limit is not None and move > limit + 1.0e-4):
                result = dict(result, ok=False, output=None, point=None)
                continue
            return target, result, move
        return target, result, None

    target, result, peak = attempt(cap)
    post.case, post.solution = target, result
    if peak is None:
        post.rejected = (
            "post-outage AC solve failed"
            if cap is None
            else "no audited dispatch within the requested MW change"
        )
        return
    post.peak_change_mw = peak
    post.change_limit_mw = cap
    failed = 0.0
    for _ in range(steps):
        if post.peak_change_mw - failed <= 1.0e-4:
            break
        limit = (failed + post.peak_change_mw) * 0.5
        target, result, peak = attempt(limit, post.solution["output"])
        if peak is None or peak >= post.peak_change_mw:
            failed = limit
        else:
            post.case, post.solution = target, result
            post.peak_change_mw, post.change_limit_mw = peak, limit


def study_couplers(
    path,
    *,
    max_closures=1,
    max_trials=8,
    max_post_checks=8,
    recovery_trials=8,
    max_extra_redispatch_mw2=None,
    max_corrective_change_mw=None,
    corrective_bisections=0,
    tol=1.0e-7,
    max_steps=240,
    **options,
) -> CouplerStudy:
    """Try closing physical bus couplers on independent copies of an offline IIDM network.

    The initial state is the strict original or the best strict single-breaker
    recovery from study_switching. Rank candidates by cuts crossed and then
    by transfer deficits. Keep a closure only on a strict intact AC solve,
    a strict subset of flagged outages and no new islanding outages. Optionally
    limit the increase in intact squared redispatch from the initial solution.
    The cap applies to each accepted closure, not to the outage dispatch. Finally
    check individual recovered candidates by removing both terminals, one
    outage per private copy. Optionally cap each generator's absolute
    change from the final intact dispatch and try narrower bounds by
    bisection. A failed trial cannot establish a minimum required change.

    This cannot establish N-1 security, switching safety or dynamic stability.
    It does not evaluate temporary emergency ratings or relay behavior.
    """
    if not isinstance(path, (str, Path)) or any(
        type(x) is not int or x < 0
        for x in (max_closures, max_trials, max_post_checks, recovery_trials, corrective_bisections)
    ):
        raise ValueError("supply an offline file and nonnegative integer study limits")
    if max_extra_redispatch_mw2 is not None and (
        not isinstance(max_extra_redispatch_mw2, Real)
        or isinstance(max_extra_redispatch_mw2, bool)
        or not math.isfinite(max_extra_redispatch_mw2)
        or max_extra_redispatch_mw2 < 0
    ):
        raise ValueError("extra squared redispatch must be finite and nonnegative")
    if max_corrective_change_mw is not None and (
        not isinstance(max_corrective_change_mw, Real)
        or isinstance(max_corrective_change_mw, bool)
        or not math.isfinite(max_corrective_change_mw)
        or max_corrective_change_mw < 0
    ):
        raise ValueError("corrective MW change must be finite and nonnegative")
    import pypowsybl as pp

    path = Path(path)
    digest = _digest(path)
    initial = study_switching(path, max_trials=recovery_trials, tol=tol, max_steps=max_steps, **options)
    study = CouplerStudy(digest, initial)
    start = initial.best_trial
    if initial.original["ok"]:
        case, solution = initial.base, initial.original
    elif start is not None:
        case, solution = start.case, start.solution
    else:
        if _digest(path) != digest:
            raise ValueError("input changed during study")
        return study
    initial_cost = solution["output"]["squared_redispatch_mw2"]
    changes = [] if start is None else [(start.breaker_id, start.open)]

    def replay():
        # Structural removals need a distinct network. A variant may share
        # equipment, and terminal disconnection can leave a one-ended shunt.
        copy = pp.network.load(str(path))
        if _digest(path) != digest:
            raise ValueError("input changed during study")
        for breaker, state in changes:
            copy.update_switches(id=breaker, open=state)
        return copy

    network = replay()
    injections = _connected_injections(network, case)

    def rebuild(copy, **change):
        updated = read_iidm(copy, **options)
        if _connected_injections(copy, updated) != injections:
            raise ValueError("changed connected injections")
        _require_same_equipment(case, updated, **change)
        return updated

    study.initial_screen = screen = screen_branch_outages(case)
    seen = set()
    accepted = 0
    while accepted < max_closures and len(study.trials) < max_trials:
        for key, pair in _candidates(network, case, screen, seen):
            if len(study.trials) >= max_trials:
                break
            seen.add(key)
            trial = CouplerTrial(key)
            study.trials.append(trial)
            try:
                candidate = replay()
                candidate.update_switches(id=key, open=False)
                changed = rebuild(candidate, joined=pair)
                after = screen_branch_outages(changed)
                if not _conflicts(after) < _conflicts(screen) or not set(after["islanding"]) <= set(
                    screen["islanding"]
                ):
                    trial.rejected = "no strict reduction without new conflicts or islands"
                    continue
                checked = changed.solve(tol=tol, max_steps=max_steps)
                if not checked["ok"]:
                    trial.rejected = "intact AC solve failed"
                    continue
                trial.squared_redispatch_mw2 = checked["output"]["squared_redispatch_mw2"]
                if (
                    max_extra_redispatch_mw2 is not None
                    and trial.squared_redispatch_mw2 - initial_cost > max_extra_redispatch_mw2
                ):
                    trial.rejected = "intact redispatch budget exceeded"
                    continue
            except (ValueError, RuntimeError, pp.PyPowsyblError) as error:
                trial.rejected = str(error)
                continue
            network = candidate
            changes.append((key, False))
            trial.removed_conflicts = sorted(_conflicts(screen) - _conflicts(after))
            case, solution, screen = changed, checked, after
            accepted += 1
            break
        else:
            break

    study.case = case
    study.solution = solution
    study.final_screen = screen
    remaining = _conflicts(screen)
    islanding = set(screen["islanding"])
    missing = [
        r
        for r in study.initial_screen["conflicts"]
        if r["outage"] not in remaining and r["outage"] not in islanding
    ]
    if missing and max_post_checks:
        for row in sorted(missing, key=lambda x: -x["excess_mva_lower_bound"])[:max_post_checks]:
            name = row["outage"]
            post = OutageTrial(name)
            study.checks.append(post)
            try:
                copy = replay()
                copy.remove_elements(name)
                post.case = rebuild(copy, outage=name)
                _check_outage(
                    post, case, solution, max_corrective_change_mw, corrective_bisections, tol, max_steps
                )
            except (ValueError, RuntimeError, pp.PyPowsyblError) as error:
                post.rejected = str(error)
    if _digest(path) != digest:
        raise ValueError("input changed during study")
    return study
