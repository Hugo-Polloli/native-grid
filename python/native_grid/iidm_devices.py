# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Offline IIDM studies with transformer stars and voltage-dependent loads."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .api import audit_ac_opf
from .iidm import IidmCase, _read_iidm


@dataclass(frozen=True)
class VoltageLoad:
    """One P and Q curve in powers of per-unit voltage magnitude."""

    name: str
    bus: int
    nominal: complex
    coefficients: np.ndarray
    powers: np.ndarray

    def value_and_slope(self, u):
        # u = |V|^2. The slope is represented by a physical shunt.
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            terms = self.coefficients * u**self.powers
            value = terms.sum(axis=1)
            slope = (terms * self.powers).sum(axis=1) / u
        if not np.isfinite([value, slope]).all():
            raise ValueError("nonfinite voltage load")
        return complex(*value), complex(*slope)


def _voltage_load(bus, key, row, kind, attrs):
    nominal = complex(row.p0, row.q0)

    def parameter(name):
        try:
            return float(attrs[name])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid {kind} parameter {name} on load {key}") from exc

    if kind == "zipModel":
        k = np.array([[parameter(f"c{i}{s}") for i in (0, 1, 2)] for s in ("p", "q")])
        if not np.allclose(k.sum(axis=1), 1.0, rtol=0.0, atol=1.0e-9):
            raise ValueError("invalid ZIP coefficients")
        coefs = k * np.array([row.p0, row.q0])[:, None]
        powers = np.array([[0.0, 0.5, 1.0]] * 2)
    elif kind == "exponentialModel":
        coefs = np.array([[row.p0], [row.q0]])
        powers = np.array([[parameter("np")], [parameter("nq")]]) * 0.5
    else:
        raise ValueError("unknown load model")
    if not np.isfinite(coefs).all() or not np.isfinite(powers).all() or (powers < 0).any():
        raise ValueError("invalid voltage-dependent load parameters")
    return VoltageLoad(key, bus, nominal, coefs, powers)


@dataclass
class IidmStudy:
    """The nominal-voltage model is for inspection. Use solve() for actual dispatch."""

    nominal: IidmCase
    windings: dict[str, list[str]]
    loads: list[VoltageLoad]

    def _at(self, voltage_pu, *, tangent):
        c = self.nominal
        g = c.grid
        delta = np.zeros(g.nb, complex)
        shunt = np.zeros_like(delta)
        for load in self.loads:
            i = load.bus
            u = voltage_pu[i] ** 2
            value, slope = load.value_and_slope(u)
            delta[i] += value - load.nominal
            if tangent:
                delta[i] -= slope * u
                shunt[i] += slope.conjugate()
        return replace(
            c,
            grid=replace(g, gs_pu=g.gs_pu + shunt.real / g.base_mva, bs_pu=g.bs_pu + shunt.imag / g.base_mva),
            demand=c.demand + np.r_[delta.real, delta.imag] / g.base_mva,
            shunt_siemens=c.shunt_siemens + shunt / c.nominal_kv**2,
        )

    def with_terminal_limits(self):
        """Apply terminal-specific current and power constraints to the nominal network."""
        return replace(self, nominal=self.nominal.with_terminal_limits())

    def _restricted(self, fraction):
        # Raising the voltage floor allows a less restrictive *sufficient*
        # MVA limit for the same amperage. No physical rating changes.
        c = self.nominal
        g, b = c.grid, c.branches
        closed = (b.fr >= 0) & (b.to >= 0)
        ends = np.column_stack((b.fr[closed], b.to[closed]))
        current = c.current_limit_a[closed]
        power = np.minimum(c.apparent_limit_mva[closed], c.active_limit_mw[closed])
        low = g.vm_min.copy()
        idx = np.unique(ends[np.isfinite(current)])
        low[idx] += fraction * (g.vm_max[idx] - low[idx])
        mva = np.sqrt(3.0) * current * (low * c.nominal_kv)[ends] / 1000.0
        rating = np.minimum(mva, power).min(axis=1) / g.base_mva
        if not np.array_equal(np.isfinite(rating), g.has_rate_mask):
            raise ValueError("unexpected thermal mask change")
        cap = np.where(g.has_rate_mask, rating, 0.0)
        restricted = replace(g, vm_min=low, rate_a=cap, rate_a_sq=cap**2)
        return replace(self, nominal=replace(c, grid=restricted))

    def solve(self, *, tol=1.0e-7, max_steps=240, max_updates=16):
        """Try the full voltage range first, then conservative current-aware subranges."""
        opts = {"tol": tol, "max_steps": max_steps, "max_updates": max_updates}
        first = self._iterate(**opts)
        if self.nominal.terminal_limits is not None:
            return first
        b = self.nominal.branches
        closed = (b.fr >= 0) & (b.to >= 0)
        if first["ok"] or not np.isfinite(self.nominal.current_limit_a[closed]).any():
            return first
        for fraction in (0.50, 0.25, 0.75):
            trial = self._restricted(fraction)
            result = trial._iterate(**opts)
            if result["ok"]:
                result["current_floor_fraction"] = fraction
                return result
        return first

    def _iterate(self, *, tol, max_steps, max_updates):
        """Iterate exact first-order shunt models, then audit the original nonlinear equations."""
        if type(max_updates) is not int or max_updates < 1:
            raise ValueError("a positive number of load updates is required")
        c = self.nominal
        if not self.loads:
            return c.solve(tol=tol, max_steps=max_steps)
        ref = np.clip(np.ones(c.grid.nb), c.grid.vm_min, c.grid.vm_max)
        warm = None
        for iteration in range(1, max_updates + 1):
            approx = self._at(ref, tangent=True)
            if warm is not None:
                approx = replace(
                    approx, source_voltage_kv=warm["voltage_kv"], source_generation_mva=warm["generation_mva"]
                )
            r = approx.solve(tol=tol, max_steps=max_steps)
            r["load_updates"] = iteration
            if not r["ok"]:
                if r["output"] is not None:
                    r["reason"] = "load approximation failed the source-unit checks"
                return dict(r, ok=False, output=None, point=None)
            out = r["output"]
            vm = np.abs(out["voltage_kv"]) / c.nominal_kv
            # At the returned voltage this new tangent matches the full
            # value AND first derivative, hence its KKT residual is exact.
            model = self._at(vm, tangent=True)
            audit = audit_ac_opf(
                model.grid,
                r["point"],
                model.demand,
                model.bounds,
                tol=min(tol, 1.0e-5),
                terminal_limits=model.terminal_limits,
            )
            fixed = self._at(vm, tangent=False)
            check = fixed._physical(out["voltage_kv"], out["generation_mva"])
            if audit["ok"] and check["max_mismatch_mva"] <= c.grid.base_mva * min(tol, 1.0e-5):
                out.update(check)
                out["voltage_load_mva"] = {x.name: x.value_and_slope(vm[x.bus] ** 2)[0] for x in self.loads}
                return dict(r, audit=audit)
            warm = out
            ref = vm
        return dict(
            r,
            ok=False,
            output=None,
            point=None,
            audit=audit,
            reason="voltage-dependent load iteration failed the final nonlinear audit",
        )


def _use_solved_controls(network):
    """Apply ONLY the stored static tap and shunt outputs in this private import."""

    def settings():
        records = {}
        for kind in ("ratio_tap_changers", "phase_tap_changers", "shunt_compensators"):
            shunt = kind == "shunt_compensators"
            attrs = (
                ["section_count", "solved_section_count", "max_section_count"]
                if shunt
                else ["side", "tap", "solved_tap_position", "low_tap", "high_tap"]
            )
            for row in getattr(network, "get_" + kind)(attributes=attrs).itertuples():
                if shunt:
                    old, new, low, high = (
                        row.section_count,
                        row.solved_section_count,
                        0,
                        row.max_section_count,
                    )
                else:
                    old, new, low, high = row.tap, row.solved_tap_position, row.low_tap, row.high_tap
                key = (kind, row.Index, "" if shunt else row.side)
                if key in records:
                    raise ValueError(f"ambiguous discrete control {key}")
                if np.isnan(new):
                    new = old
                if not low <= new <= high or int(new) != new:
                    raise ValueError(f"invalid solved control position on {key}")
                records[key] = (None if np.isnan(old) else int(old), int(new))
        return records

    previous = settings()
    network.apply_solved_tap_position_and_section_count_values()
    current = settings()
    if current.keys() != previous.keys() or any(current[k][0] != value[1] for k, value in previous.items()):
        raise ValueError("stored tap and shunt controls did not replay exactly")
    return [
        {"equipment": kind, "id": name, "side": side, "scheduled": old, "solved": new}
        for (kind, name, side), (old, new) in previous.items()
        if old != new
    ]


def read_iidm_study(
    path,
    *,
    synchronous_component=None,
    base_mva=100.0,
    voltage_band_pu=None,
    reactive_band_mvar=None,
    control_svcs=True,
    hvdc_setpoints=False,
    fix_unbounded_generators=False,
    solved_controls=False,
    terminal_limits=False,
):
    """Read an offline file. Only real buses use the supplied voltage band.

    Set terminal_limits=True to apply IidmStudy.with_terminal_limits at import.
    """
    import pypowsybl as pp

    if not isinstance(path, (str, Path)) or not str(path):
        raise ValueError("provide a path to an offline IIDM-compatible file")
    if not all(
        type(v) is bool
        for v in (control_svcs, hvdc_setpoints, fix_unbounded_generators, solved_controls, terminal_limits)
    ):
        raise ValueError("IIDM control policies must be booleans")
    network = pp.network.load(str(path))
    changes = _use_solved_controls(network) if solved_controls else None
    records = {}

    def collect(key, row, kind, attrs):
        if key in records:
            raise ValueError("multiple voltage models on one load")
        records[key] = (row, kind, attrs)

    c = _read_iidm(
        network,
        synchronous_component=synchronous_component,
        base_mva=base_mva,
        voltage_band_pu=voltage_band_pu,
        reactive_band_mvar=reactive_band_mvar,
        control_svcs=control_svcs,
        load_collector=collect,
        hvdc_setpoints=hvdc_setpoints,
        fix_unbounded_generators=fix_unbounded_generators,
    )
    if solved_controls:
        c.assumptions["solved_controls"] = changes
    by_id = {key: i for i, key in enumerate(c.bus_ids)}
    loads = [
        _voltage_load(by_id[row.bus_id], key, row, kind, attrs) for key, (row, kind, attrs) in records.items()
    ]
    windings = {k: v["legs"] for k, v in c.assumptions.get("transformer_stars", {}).items()}
    study = IidmStudy(c, windings, loads)
    return study.with_terminal_limits() if terminal_limits else study
