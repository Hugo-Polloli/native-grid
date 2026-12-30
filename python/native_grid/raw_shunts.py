# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""GO-style RAW shunt schedules, always followed by fixed-setting hard AC dispatch."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace
import itertools
import math
from pathlib import Path

import numpy as np

from .api import OpfSolver
from .iidm_devices import IidmStudy
from .iidm_diagnostics import _limited_bridge_areas
from .raw33 import _fields, _records, read_raw33


@dataclass(frozen=True)
class _Shunt:
    bus: str
    i: int
    initial: float
    blocks: tuple[tuple[int, float], ...]

    @property
    def bounds(self):
        full = [n * b for n, b in self.blocks]
        return math.fsum(min(0.0, x) for x in full), math.fsum(max(0.0, x) for x in full)

    def decode(self, setting, mode):
        if mode == "continuous":
            low, high = self.bounds
            if type(setting) not in (int, float) or not low <= setting <= high:
                raise ValueError(f"invalid continuous shunt at bus {self.bus}")
            return float(setting)
        if not isinstance(setting, list) or len(setting) != len(self.blocks):
            raise ValueError(f"wrong number of shunt blocks at bus {self.bus}")
        for k, (n, _) in zip(setting, self.blocks):
            if type(k) is not int or not 0 <= k <= n:
                raise ValueError(f"invalid shunt step at bus {self.bus}")
        return math.fsum(k * b for k, (_, b) in zip(setting, self.blocks))

    def project(self, target, mode):
        low, high = self.bounds
        target = min(max(float(target), low), high)
        if mode == "continuous":
            return target
        if not self.blocks:
            return []

        # Split the at most eight blocks so neither partial table is large.
        # With huge step counts use bounded coordinate rounding instead.
        def size(b):
            return math.prod(n + 1 for n, _ in b)

        p = min(range(len(self.blocks) + 1), key=lambda j: max(size(self.blocks[:j]), size(self.blocks[j:])))
        left, right = self.blocks[:p], self.blocks[p:]
        if max(size(left), size(right)) > 4096:
            levels = [0] * len(self.blocks)
            order = sorted(range(len(levels)), key=lambda j: -abs(self.blocks[j][1]))
            for _ in range(2):
                for i in order:
                    n, b = self.blocks[i]
                    other = math.fsum(
                        k * t for j, (k, (_, t)) in enumerate(zip(levels, self.blocks)) if j != i
                    )
                    # The quotient can overflow even with finite block
                    # totals. Saturate it before converting to an integer.
                    levels[i] = round(max(0.0, min(float(n), (target - other) / b)))
            return levels

        def sums(rows):
            for levels in itertools.product(*(range(n + 1) for n, _ in rows)):
                yield math.fsum(k * b for k, (_, b) in zip(levels, rows)), levels

        ordered = sorted(sums(right))
        values = [x for x, _ in ordered]
        best = None
        for x, a in sums(left):
            j = bisect_left(values, target - x)
            for y, b in ordered[max(j - 1, 0) : j + 1]:
                candidate = (abs(x + y - target), a + b)
                if best is None or candidate < best:
                    best = candidate
        return list(best[1])


def _devices(raw, case):
    indices = {bus: i for i, bus in enumerate(case.bus_ids)}
    devices = []
    for record in _records(raw)[1]["SWITCHED SHUNT"]:
        r = _fields(record, range(10, 27, 2), (8,))
        if not r[3]:
            continue
        bus = str(int(r[0]))
        blocks = []
        for n, b in zip(r[10::2], r[11::2]):
            if not n.is_integer() or n < 0 or n > 2**31 - 1 or not math.isfinite(n * b):
                raise ValueError(f"invalid shunt block at bus {bus}")
            if n == 0 or b == 0:
                break
            blocks.append((int(n), b))
        bank = _Shunt(bus, indices[bus], r[9], tuple(blocks))
        _validate_scales(bank, case)
        devices.append(bank)
    return devices


def _validate_scales(bank, case):
    """Reject an unrepresentable schedule even if BINIT itself is small."""
    i = bank.i
    g = case.grid
    try:
        lo, hi = bank.bounds
        kv2 = float(case.nominal_kv[i]) ** 2
        vmax2 = max(float(g.vm_max[i]), 1.0) ** 2
        scale = vmax2 / g.base_mva
        checks = [lo, hi, hi - lo, kv2, scale]
        for value in (lo, 0.0, hi):
            change = value - bank.initial
            checks.extend(
                (
                    change,
                    value * scale,
                    float(g.bs_pu[i]) + change / g.base_mva,
                    float(case.shunt_siemens[i].imag) + change / kv2,
                )
            )
        if all(map(math.isfinite, checks)):
            return
    except ArithmeticError as exc:
        raise ValueError(f"unrepresentable shunt range at bus {bank.bus}") from exc
    raise ValueError(f"unrepresentable shunt range at bus {bank.bus}")


def _apply(study, devices, settings, mode):
    c = study.nominal
    g = c.grid
    if not isinstance(settings, dict) or settings.keys() != {s.bus for s in devices}:
        raise ValueError("shunt settings must cover every active RAW bank")
    bs = g.bs_pu.copy()
    shunt = c.shunt_siemens.copy()
    moved = 0
    for s in devices:
        delta = s.decode(settings[s.bus], mode) - s.initial
        bs[s.i] += delta / g.base_mva
        shunt[s.i] += 1j * delta / c.nominal_kv[s.i] ** 2
        moved += int(abs(delta) > 1.0e-9)
    if not np.isfinite(bs).all() or not np.isfinite(shunt).all():
        raise ValueError("nonfinite RAW shunt conversion")
    assumptions = dict(c.assumptions)
    assumptions.pop("switched_shunts_at_binit")
    record = {k: (list(v) if mode == "steps" else float(v)) for k, v in settings.items()}
    assumptions.update(raw_shunt_mode=mode, raw_shunt_settings=record, shunt_changes=moved)
    final = replace(c, grid=replace(g, bs_pu=bs), shunt_siemens=shunt, assumptions=assumptions)
    return replace(study, nominal=final)


@dataclass(frozen=True)
class RawShuntStudy:
    """A fixed-dispatch model and the available shunt controls from the same input."""

    base: IidmStudy
    mode: str
    devices: tuple[_Shunt, ...]

    def at(self, settings: dict) -> IidmStudy:
        """Validate all controls and build the corresponding fixed-setting AC grid."""
        return _apply(self.base, self.devices, settings, self.mode)

    def initial(self) -> IidmStudy:
        """Project BINIT onto the specified continuous intervals or integer blocks."""
        return self.at({s.bus: s.project(s.initial, self.mode) for s in self.devices})

    def _local_balance(self, initial: IidmStudy):
        # Transfer bounds can be inconclusive at extreme scales. Preserve
        # the initial result and the independent fleet-wide proposals.
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
                return self._balance_areas(initial)
        except (ValueError, ArithmeticError):
            return None

    def _balance_areas(self, initial: IidmStudy):
        # A local Q imbalance can overload the sole connection to a group
        # of buses. Estimate that imbalance at the input voltage. Ignore
        # branch charging and losses only in this proposal.
        c = initial.nominal
        g = c.grid
        settings = dict(c.assumptions["raw_shunt_settings"])
        by_bus = {s.i: s for s in self.devices}
        vm = np.clip(np.abs(c.source_voltage_kv) / c.nominal_kv, g.vm_min, g.vm_max)
        qg = np.clip(c.source_generation_mva.imag / g.base_mva, g.qg_min, g.qg_max)
        net = np.bincount(g.gen_bus_idx, weights=qg, minlength=g.nb)
        net = g.base_mva * (net + g.bs_pu * vm**2 - c.demand[g.nb :])
        if not np.isfinite(net).all():
            return None
        for area in _limited_bridge_areas(initial):
            # Do not undo a smaller area's repair when a parent cut is
            # processed. Its new injection is still in the parent sum.
            banks = [by_bus.pop(i) for i in area if i in by_bus]
            if not banks:
                continue
            q = math.fsum(net[area])
            if not math.isfinite(q) or q == 0:
                continue
            for s in sorted(banks, key=lambda b: b.bounds[0] - b.bounds[1]):
                v2 = float(vm[s.i]) ** 2
                if not (v2 > 0 and math.isfinite(v2)):
                    continue
                old = s.decode(settings[s.bus], self.mode)
                requested = old - q / v2
                if not math.isfinite(requested):
                    continue
                target = s.project(requested, self.mode)
                change = (s.decode(target, self.mode) - old) * v2
                if math.isfinite(change) and abs(q + change) < abs(q):
                    settings[s.bus] = target
                    net[s.i] += change
                    q += change
        return None if settings == c.assumptions["raw_shunt_settings"] else self.at(settings)

    def _propose(self, vref):
        # A temporary zero-MW reactive device replaces each bank. Its Q box
        # only generates proposals. No auxiliary point is eligible for export.
        c = self.base.nominal
        g = c.grid
        n = len(self.devices)
        bus = np.array([s.i for s in self.devices], dtype=int)
        fixed = g.bs_pu.copy()
        fixed[bus] -= np.array([s.initial for s in self.devices]) / g.base_mva
        low, high = np.asarray([s.bounds for s in self.devices]).T * (vref[bus] ** 2 / g.base_mva)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.isfinite(fixed).all()):
            raise ValueError("nonfinite RAW reactive bounds")
        zeros = np.zeros(n)
        aux = replace(
            g,
            ng=g.ng + n,
            bs_pu=fixed,
            gen_bus_idx=np.r_[g.gen_bus_idx, bus],
            pg_min=np.r_[g.pg_min, zeros],
            pg_max=np.r_[g.pg_max, zeros],
            qg_min=np.r_[g.qg_min, low],
            qg_max=np.r_[g.qg_max, high],
            free_pg_mask=np.r_[g.free_pg_mask, np.zeros(n, dtype=bool)],
            free_qg_mask=np.r_[g.free_qg_mask, high > low],
            c2=np.r_[g.c2, zeros],
            c1=np.r_[g.c1, zeros],
            c0=np.r_[g.c0, zeros],
        )
        result = OpfSolver(aux, c.bounds, terminal_limits=c.terminal_limits).solve(c.demand, tol=4e-8)
        if not result["ok"]:
            return None
        vm, va, pg, qg = np.split(result["point"].x, [g.nb, 2 * g.nb, 2 * g.nb + aux.ng])
        requested = qg[g.ng :] * g.base_mva / vm[bus] ** 2
        settings = {s.bus: s.project(value, self.mode) for s, value in zip(self.devices, requested)}
        study = self.at(settings)
        voltage = vm * c.nominal_kv * np.exp(1j * va)
        generation = (pg[: g.ng] + 1j * qg[: g.ng]) * g.base_mva
        # Only the temporary warm start sees the auxiliary values. The
        # returned case retains the source measurements and the original PG.
        warm = replace(study.nominal, source_voltage_kv=voltage, source_generation_mva=generation)
        return study, warm.solve()

    def solve(self) -> tuple[IidmStudy, dict]:
        """Prefer the initial or local bank settings on numerical dispatch ties.

        Compare squared MW movement only between accepted fixed-setting AC
        solves. Changes smaller than 1e-5 MW² or 1e-10 relative do not justify
        a different fleet-wide schedule. This does not optimize switching cost.
        """
        initial = self.initial()
        best = initial.solve()
        chosen = initial
        tries = 1
        tie_mw2 = 1.0e-5
        if self.devices and not best["ok"]:
            local = self._local_balance(initial)
            if local is not None:
                trial = local.solve()
                tries += 1
                if trial["ok"]:
                    chosen, best = local, trial
        # A nonnegative objective this close to zero leaves no room for
        # a material improvement, even if a relaxed proposal were perfect.
        if best["ok"] and best["output"]["squared_redispatch_mw2"] <= tie_mw2:
            return chosen, dict(best, shunt_dispatches=tries)
        g = initial.nominal.grid
        # Start with the nominal Q interval. At the lower voltage limit
        # the interval is feasible over the entire box for continuous banks.
        # The upper-limit relaxation gives a last proposal if necessary.
        if self.devices:
            for vref in (np.ones(g.nb), g.vm_min, g.vm_max):
                proposed = self._propose(vref)
                if proposed is None:
                    continue
                study, trial = proposed
                tries += 1
                if trial["ok"]:
                    before = best["output"]["squared_redispatch_mw2"] if best["ok"] else math.inf
                    after = trial["output"]["squared_redispatch_mw2"]
                    if after < before and not math.isclose(after, before, abs_tol=tie_mw2, rel_tol=1.0e-10):
                        chosen, best = study, trial
                    break
        return chosen, dict(best, shunt_dispatches=tries)


def read_raw33_shunts(source: str | Path | bytes, *, mode: str, go_ratings: bool = False) -> RawShuntStudy:
    """Use GO switched-shunt block data for active banks, irrespective of MODSW.

    The continuous mode follows C1. The steps mode follows C2. Both
    keep the original static PG targets and all non-shunt grid constraints.
    """
    if mode not in ("continuous", "steps"):
        raise ValueError("use continuous or steps for RAW shunt schedules")
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    base = read_raw33(raw, go_ratings=go_ratings)
    return RawShuntStudy(base, mode, tuple(_devices(raw, base.nominal)))
