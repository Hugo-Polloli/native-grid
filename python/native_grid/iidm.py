# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Load an IIDM bus view into native-grid, with explicit snapshot assumptions.

PyPowSyBl handles XIIDM, CGMES and PSS/E parsing. This adapter does no load
flow in PyPowSyBl. It translates one synchronous AC component, respects
the selected controls and minimizes squared redispatch in MW from the source
generator targets. No energy prices are inferred from network data.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from .api import Grid, OpfPoint, OpfSolver, ThermalTcrpConfig, VoltageTcrpConfig


@dataclass
class _Branches:
    ids: np.ndarray
    fr: np.ndarray
    to: np.ndarray
    z: np.ndarray
    y1: np.ndarray
    y2: np.ndarray
    ratio: np.ndarray
    measured: np.ndarray

    def flows(self, voltage):
        """Recompute terminal MVA in physical kV, ohms and siemens.

        For a one-ended branch, eliminate the floating voltage by setting
        the remote current to zero. The open end is never mapped to a bus.
        """
        left, right = self.fr >= 0, self.to >= 0
        vf = voltage[np.maximum(self.fr, 0)] * self.ratio
        vt = voltage[np.maximum(self.to, 0)]
        vf[~left] = vt[~left] / (1.0 + self.z[~left] * self.y1[~left])
        vt[~right] = vf[~right] / (1.0 + self.z[~right] * self.y2[~right])
        current = (vf - vt) / self.z
        sf = np.where(left, vf * np.conj(current + self.y1 * vf), 0.0)
        st = np.where(right, vt * np.conj(-current + self.y2 * vt), 0.0)
        return np.column_stack((sf, st))

    def open_shunts(self):
        """Equivalent siemens at the connected terminal of each one-ended branch."""
        live = (self.fr < 0) | (self.to < 0)
        first = self.fr[live] >= 0
        bus = np.where(first, self.fr[live], self.to[live])
        remote = np.where(first, self.y2[live], self.y1[live])
        local = np.where(first, self.y1[live], self.y2[live])
        y = local + remote / (1.0 + remote * self.z[live])
        return live, bus, y * np.where(first, np.abs(self.ratio[live]) ** 2, 1.0)


@dataclass
class IidmCase:
    """One synchronous component with source identifiers and a physical flow check."""

    grid: Grid
    bounds: np.ndarray
    demand: np.ndarray
    bus_ids: np.ndarray
    generator_ids: np.ndarray
    branches: _Branches
    nominal_kv: np.ndarray
    shunt_siemens: np.ndarray
    target_mw: np.ndarray
    current_limit_a: np.ndarray
    apparent_limit_mva: np.ndarray
    active_limit_mw: np.ndarray
    source_voltage_kv: np.ndarray
    source_generation_mva: np.ndarray
    source_demand_mva: np.ndarray
    svc_limits_siemens: np.ndarray
    assumptions: dict
    terminal_limits: np.ndarray | None = None

    def _physical(self, voltage, generation, measured=False):
        branch_mva = self.branches.flows(voltage)
        base = self.grid.base_mva
        mismatch = (
            -self.source_demand_mva
            if measured
            else -(self.demand[: self.grid.nb] + 1j * self.demand[self.grid.nb :]) * base
        )
        mismatch -= np.conj(self.shunt_siemens) * np.abs(voltage) ** 2
        np.add.at(mismatch, self.grid.gen_bus_idx, generation)
        current_a = np.zeros_like(branch_mva.real)
        for side, buses in enumerate((self.branches.fr, self.branches.to)):
            idx = buses >= 0
            flow = branch_mva[idx, side]
            np.add.at(mismatch, buses[idx], -flow)
            current_a[idx, side] = 1000.0 * np.abs(flow) / (np.sqrt(3.0) * np.abs(voltage[buses[idx]]))
        # Controllable SVCs are appended as zero-active-power devices. Use
        # the solved local kV, even when they regulate a remote terminal.
        n_svc = len(self.svc_limits_siemens)
        buses = self.grid.gen_bus_idx[self.grid.ng - n_svc :]
        squared = np.abs(voltage[buses]) ** 2
        reactive = generation.imag[self.grid.ng - n_svc :]
        bounds = self.svc_limits_siemens * squared[:, None]
        excess = np.maximum(bounds[:, 0] - reactive, reactive - bounds[:, 1])
        return {
            "branch_mva": branch_mva,
            "branch_current_a": current_a,
            "svc_siemens": reactive / squared,
            "max_svc_excess_mvar": float(np.max(excess, initial=0.0)),
            "max_mismatch_mva": float(np.max(np.abs(mismatch))),
            "max_current_excess_a": float(np.max(current_a - self.current_limit_a, initial=0.0)),
            "max_apparent_excess_mva": float(
                np.max(np.abs(branch_mva) - self.apparent_limit_mva, initial=0.0)
            ),
            "max_active_excess_mw": float(
                np.max(np.abs(branch_mva.real) - self.active_limit_mw, initial=0.0)
            ),
        }

    def audit_snapshot(self):
        """Compare stored IIDM terminal measurements with the input phasors."""
        if (
            not np.isfinite(self.source_voltage_kv).all()
            or np.any(np.abs(self.source_voltage_kv) <= 0.0)
            or not np.isfinite(self.source_generation_mva).all()
            or not np.isfinite(self.source_demand_mva).all()
        ):
            raise ValueError("the network has no complete solved operating point")
        output = self._physical(self.source_voltage_kv, self.source_generation_mva, measured=True)
        live = np.column_stack((self.branches.fr >= 0, self.branches.to >= 0))
        if self.assumptions.get("transformer_stars"):
            live[self.branches.to >= self.grid.nb - len(self.assumptions["transformer_stars"]), 1] = False
        measured = self.branches.measured
        if not np.isfinite(measured[live]).all():
            raise ValueError("missing in-service terminal measurements")
        error = np.abs(measured[live] - output["branch_mva"][live])
        return dict(output, measured_terminals=int(error.size), max_terminal_error_mva=float(error.max()))

    def radial_voltage_conflicts(self):
        """Find fixed-injection leaf buses whose allowed voltages cannot coexist.

        For a leaf with squared magnitude w, net injection S and one neighbor,
        the balance equation forces |V_neighbor|² = |S - w conj(Yii)|² /
        (w |Yij|²). This scalar function is convex. Its extrema on the voltage
        interval give a necessary condition, even without any thermal constraints.
        No conflicts is not a feasibility certificate.
        """
        g = self.grid
        buses = np.r_[g.f_idx, g.t_idx]
        remote = np.r_[g.t_idx, g.f_idx]
        degree = np.bincount(buses, minlength=g.nb)
        degree[g.gen_bus_idx] = 0
        leaf = degree[buses] == 1
        i, j = buses[leaf], remote[leaf]
        diagonal = np.r_[g.Gff + 1j * g.Bff, g.Gtt + 1j * g.Btt][leaf] + g.gs_pu[i] + 1j * g.bs_pu[i]
        mutual = np.r_[g.Gft + 1j * g.Bft, g.Gtf + 1j * g.Btf][leaf]
        s = -(self.demand[i] + 1j * self.demand[g.nb + i])
        lo, hi = g.vm_min[i] ** 2, g.vm_max[i] ** 2
        vertex = np.divide(np.abs(s), np.abs(diagonal), out=hi.copy(), where=np.abs(diagonal) > 0)

        def magnitude(w):
            return np.abs(s - w * diagonal.conj()) / (np.sqrt(w) * np.abs(mutual))

        low = magnitude(np.clip(vertex, lo, hi))
        high = np.maximum(magnitude(lo), magnitude(hi))
        conflict = (low > g.vm_max[j] + 1e-8) | (high < g.vm_min[j] - 1e-8)
        return [
            {
                "leaf": self.bus_ids[i[k]],
                "neighbor": self.bus_ids[j[k]],
                "required_neighbor_pu": (float(low[k]), float(high[k])),
                "allowed_neighbor_pu": (float(g.vm_min[j[k]]), float(g.vm_max[j[k]])),
            }
            for k in np.flatnonzero(conflict)
        ]

    def with_terminal_limits(self):
        """Use a separate hard bound for each closed AC equipment terminal.

        The cap on squared apparent power is affine in squared voltage.
        Current and MVA limits are exact when one dominates. For a crossing,
        use the lower chord of their concave minimum on the voltage interval.
        An active-only rating remains a sufficient apparent power constraint.
        """
        c = self
        g, b = c.grid, c.branches
        closed = (b.fr >= 0) & (b.to >= 0)
        ends = np.column_stack((b.fr[closed], b.to[closed]))
        current = c.current_limit_a[closed]
        power = np.minimum(c.apparent_limit_mva[closed], c.active_limit_mw[closed])
        lo, hi = g.vm_min[ends] ** 2, g.vm_max[ends] ** 2
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            slope = (np.sqrt(3.0) * c.nominal_kv[ends] * current / (1000.0 * g.base_mva)) ** 2
            cap = (power / g.base_mva) ** 2
            active = np.isfinite(current) | np.isfinite(power)
            if np.any(np.isnan(slope) | np.isnan(cap)) or np.any((slope <= 0.0) | (cap <= 0.0)):
                raise ValueError("invalid terminal ratings")
            # Compare products only for terminals that have both ratings.
            # An absent current cap is infinite. Multiplying it by a tiny
            # squared voltage that rounds to zero is undefined.
            current_only = np.isfinite(current)
            power_only = np.isfinite(power)
            both = current_only & power_only
            current_only[both] = slope[both] * hi[both] <= cap[both]
            power_only[both] = ~current_only[both] & (cap[both] <= slope[both] * lo[both])
            mixed = active & ~current_only & ~power_only
            a = np.where(power_only, cap, 0.0)
            beta = np.where(current_only, slope, 0.0)
            if mixed.any():
                lower, upper = lo[mixed], hi[mixed]
                rate, maximum = slope[mixed], cap[mixed]
                blend = (maximum - rate * lower) / (upper - lower)
                # Round the chord inward at both endpoints. The physical replay
                # also compares both terminal currents and powers in source units.
                beta[mixed] = np.minimum(blend, rate)
                a[mixed] = np.maximum(
                    0.0, np.minimum(lower * (rate - beta[mixed]), maximum - upper * beta[mixed])
                )
            table = np.stack((a, beta), axis=2).reshape(g.ne, 4)
        if not np.isfinite(table).all() or not np.array_equal(active.any(axis=1), g.has_rate_mask):
            raise ValueError("terminal bounds disagree with rated branches")
        info = {
            "current": int(current_only.sum()),
            "power": int(power_only.sum()),
            "mixed_chords": int(mixed.sum()),
            "unrated": int((~active).sum()),
        }
        options = dict(
            c.assumptions,
            thermal_model="per-terminal current, MVA and conservative absolute MW limits",
            terminal_limits=info,
        )
        return replace(c, terminal_limits=table, assumptions=options)

    def solve(self, *, tol=1e-7, max_steps=240):
        """Hard-constrained AC redispatch and independent physical current check."""
        return self._dispatch(tol, max_steps, diagnostic=False)

    def diagnose(self, *, tol=1e-7, max_steps=240):
        """Solve an explicitly elastic diagnostic with hard nodal power balance.

        The violation penalties are numerical weights, not market prices.
        Only a separate solve() may be reported as a successful hard solve.
        """
        return self._dispatch(tol, max_steps, diagnostic=True)

    def _dispatch(self, tol, max_steps, diagnostic):
        grid = self.grid
        warm = None
        if (
            np.isfinite(self.source_voltage_kv).all()
            and np.all(np.abs(self.source_voltage_kv) > 0.0)
            and np.isfinite(self.source_generation_mva).all()
        ):
            vm = np.clip(np.abs(self.source_voltage_kv) / self.nominal_kv, grid.vm_min, grid.vm_max)
            va = np.angle(self.source_voltage_kv / self.source_voltage_kv[grid.slack_idx[0]])
            pg = np.clip(self.source_generation_mva.real / grid.base_mva, grid.pg_min, grid.pg_max)
            qg = np.clip(self.source_generation_mva.imag / grid.base_mva, grid.qg_min, grid.qg_max)
            x = np.concatenate((vm, va, pg, qg))
            warm = OpfPoint(
                x=x,
                lam_g=np.zeros(2 * (grid.nb + int(grid.has_rate_mask.sum()))),
                lam_x=np.zeros_like(x),
                angle=np.zeros(grid.ne),
            )
        solver = OpfSolver(
            grid,
            self.bounds,
            thermal_tcrp=ThermalTcrpConfig() if diagnostic else None,
            voltage_tcrp=VoltageTcrpConfig(enabled=True) if diagnostic else None,
            terminal_limits=None if diagnostic else self.terminal_limits,
        )
        result = solver.solve(
            self.demand,
            tol=tol,
            max_steps=max_steps,
            warm_start=warm,
        )
        if diagnostic:
            result.update(diagnostic_ok=False, radial_conflicts=self.radial_voltage_conflicts())
        if not result["ok"] or result["point"] is None:
            return dict(result, ok=False, output=None)
        accepted, output = self.checked_output(
            result["point"], result["audit"], tol=tol, diagnostic=diagnostic
        )
        if diagnostic:
            return dict(result, ok=False, diagnostic_ok=accepted, output=output)
        if not accepted and tol > 0:
            # The native infinity norm bounds P and Q separately. Their
            # complex magnitude can exceed that tolerance by sqrt(2).
            # Tighten the internal solve, then check the original bounds.
            retry = solver.solve(
                self.demand, tol=0.4 * tol, max_steps=max_steps, damping=1e-8, warm_start=result["point"]
            )
            if retry["ok"] and retry["point"] is not None:
                ok, checked = self.checked_output(retry["point"], retry["audit"], tol=tol)
                if ok:
                    return dict(
                        retry,
                        ok=True,
                        output=checked,
                        refinement="source balance",
                        iters=result["iters"] + retry["iters"],
                        wall_ms=result["wall_ms"] + retry["wall_ms"],
                    )
        return dict(result, ok=accepted, output=output)

    def checked_output(self, point, audit, *, tol, diagnostic=False):
        """Recompute all source-unit outputs after a native audit of the same point."""
        grid = self.grid
        vm, va, pg, qg = np.split(point.x, [grid.nb, 2 * grid.nb, 2 * grid.nb + grid.ng])
        voltage = vm * self.nominal_kv * np.exp(1j * va)
        generation = (pg + 1j * qg) * grid.base_mva
        output = self._physical(voltage, generation)
        objective = float(np.sum((generation.real - self.target_mw) ** 2))
        voltage_excess = np.maximum(0.0, np.maximum(grid.vm_min - vm, vm - grid.vm_max))
        output.update(
            voltage_kv=voltage,
            generation_mva=generation,
            squared_redispatch_mw2=objective,
            voltage_excess_pu=voltage_excess,
            max_voltage_excess_pu=float(voltage_excess.max()),
        )
        balanced = (
            audit["ok"]
            and abs(audit["cost"] - objective) <= 1e-5 * max(1.0, objective, abs(audit["cost"]))
            and output["max_mismatch_mva"] <= grid.base_mva * 1e-5
        )
        stars = len(self.assumptions.get("transformer_stars", {}))
        if stars:
            margin = np.minimum(vm[-stars:] - grid.vm_min[-stars:], grid.vm_max[-stars:] - vm[-stars:])
            balanced = balanced and np.min(margin) > 1.0e-5
        if diagnostic:
            return bool(balanced), output
        ok = (
            balanced
            and audit["kkt"] < min(tol, 1e-5)
            and audit["ineq"] < min(tol, 1e-5)
            and output["max_mismatch_mva"] <= grid.base_mva * min(tol, 1e-5)
            and output["max_voltage_excess_pu"] <= 1e-5
            and output["max_current_excess_a"] <= 1e-3
            and output["max_apparent_excess_mva"] <= 1e-4
            and output["max_active_excess_mw"] <= 1e-4
            and output["max_svc_excess_mvar"] <= 1e-4
        )
        return bool(ok), output


def _values(table, column):
    return table[column].to_numpy(dtype=float)


def _complex(table, real, imag):
    return _values(table, real) + 1j * _values(table, imag)


def _tie_branches(network, index, paired):
    """Eliminate the common boundary node of paired AC half-lines.

    The two shunts are at the external terminals. No load or generation
    is applied at the eliminated boundary. Limits use the tie-line ID.
    """
    sides = ["boundary_line1_id", "boundary_line2_id"]
    links = network.get_tie_lines(attributes=sides + ["connected1", "connected2"])
    links = links[links[sides].isin(paired.index).any(axis=1)]
    if not links[["connected1", "connected2"]].all(axis=None):
        raise ValueError("partially connected tie line")
    ids = links[sides].to_numpy().ravel()
    if len(set(ids)) != len(ids) or set(ids) != set(paired.index):
        raise ValueError("inconsistent tie line boundary terminals")
    half = network.get_boundary_lines(attributes=["bus_id", "r", "x", "g", "b", "p", "q"])
    left, right = (half.loc[links[side]] for side in sides)
    z = _complex(left, "r", "x") + _complex(right, "r", "x")
    ends = []
    for frame in (left, right):
        y = _complex(frame, "g", "b")
        if np.any((_complex(frame, "r", "x") == 0) & (y != 0)):
            raise ValueError("ambiguous shunt on zero-impedance tie line half")
        ends.append(y)
    return (
        links.index.to_numpy(),
        index.get_indexer(left.bus_id),
        index.get_indexer(right.bus_id),
        z,
        *ends,
        np.ones(len(links), dtype=complex),
        np.column_stack((_complex(left, "p", "q"), _complex(right, "p", "q"))),
    )


def _transformer_stars(windings, index, kv, vm, source_voltage):
    """Make SI pi legs, deriving the neutral phasor from zero net current."""
    stars = {}
    legs = []
    internal = []
    for row in windings.itertuples():
        name = row.Index
        positions = index.get_indexer([row.bus1_id, row.bus2_id, row.bus3_id])
        if (positions < 0).all():
            continue
        if not (row.connected1 and row.connected2 and row.connected3) or (positions < 0).any():
            raise ValueError("all three transformer terminals must be in service in the selected component")
        neutral = f"{name}:neutral"
        if neutral in index:
            raise ValueError("transformer neutral collides with a source bus")
        rated = float(row.rated_u0)
        if not np.isfinite(rated) or rated <= 0:
            raise ValueError("invalid transformer neutral voltage base")
        tags = []
        series = []
        ratios = []
        for i, bus in enumerate(positions, 1):
            z = complex(getattr(row, f"r{i}_at_current_tap"), getattr(row, f"x{i}_at_current_tap"))
            y = complex(getattr(row, f"g{i}_at_current_tap"), getattr(row, f"b{i}_at_current_tap"))
            rho = getattr(row, f"rho{i}")
            alpha = getattr(row, f"alpha{i}")
            if not np.isfinite([z, y, rho, alpha]).all() or rho <= 0 or z == 0.0:
                raise ValueError("invalid transformer leg")
            ratio = rho * np.exp(1j * np.deg2rad(alpha))
            tags.append(f"{name}:leg:{i}")
            power = complex(getattr(row, f"p{i}"), getattr(row, f"q{i}"))
            legs.append(
                (tags[-1], bus, len(index) + len(internal), z, y, 0j, ratio, [power, complex(np.nan, np.nan)])
            )
            series.append(1 / z)
            ratios.append(ratio)
        total = sum(series)
        if not np.isfinite(series).all() or abs(total) <= 1.0e-12 * sum(map(abs, series)):
            raise ValueError("singular transformer neutral")
        weights = np.multiply(series, ratios) / total
        upper = 1.05 * np.dot(abs(weights), kv[positions] * vm[positions, 1]) / rated
        if not np.isfinite(upper) or upper <= 1.0e-3:
            raise ValueError("invalid transformer neutral voltage envelope")
        voltage = weights @ source_voltage[positions]
        internal.append((neutral, rated, upper, voltage))
        stars[name] = {"bus": neutral, "legs": tags}
    if not legs:
        return None, stars, internal
    return tuple(np.asarray(column) for column in zip(*legs)), stars, internal


def _branches(network, index, ties=None, transformer_legs=None):
    blocks = []
    for kind in ("lines", "2_windings_transformers"):
        params = (
            ["r", "x", "g1", "b1", "g2", "b2"]
            if kind == "lines"
            else [
                "r_at_current_tap",
                "x_at_current_tap",
                "g_at_current_tap",
                "b_at_current_tap",
                "rho",
                "alpha",
            ]
        )
        frame = getattr(network, "get_" + kind)(
            attributes=["bus1_id", "bus2_id", "connected1", "connected2", "p1", "q1", "p2", "q2", *params]
        )
        fr = index.get_indexer(frame.bus1_id)
        to = index.get_indexer(frame.bus2_id)
        included = (fr >= 0) | (to >= 0)
        part = frame.loc[included]
        if np.any((fr[included] >= 0) != part.connected1) or np.any((to[included] >= 0) != part.connected2):
            raise ValueError("connected branch terminal is outside the requested component")
        if kind == "lines":
            z = _complex(part, "r", "x")
            yf, yt = _complex(part, "g1", "b1"), _complex(part, "g2", "b2")
            ratio = np.ones(len(part), dtype=complex)
        else:
            z = _complex(part, "r_at_current_tap", "x_at_current_tap")
            yf = _complex(part, "g_at_current_tap", "b_at_current_tap")
            yt = np.zeros_like(yf)
            rho = _values(part, "rho")
            if not np.isfinite(rho).all() or np.any(rho <= 0.0):
                raise ValueError("invalid transformer ratio")
            ratio = rho * np.exp(1j * np.deg2rad(_values(part, "alpha")))
        meas = np.column_stack((_complex(part, "p1", "q1"), _complex(part, "p2", "q2")))
        blocks.append((part.index.to_numpy(), fr[included], to[included], z, yf, yt, ratio, meas))
    if ties is not None:
        blocks.append(ties)
    if transformer_legs is not None:
        blocks.append(transformer_legs)
    branches = _Branches(*(np.concatenate(columns) for columns in zip(*blocks)))
    if len(set(branches.ids)) != len(branches.ids):
        raise ValueError("branch identifier collision")
    if not all(np.isfinite(a).all() for a in (branches.z, branches.y1, branches.y2, branches.ratio)):
        raise ValueError("nonfinite line or transformer data")
    if np.any(branches.z == 0.0) or np.any(np.abs(branches.ratio) == 0.0):
        raise ValueError("unsupported zero series impedance or transformer ratio")
    return branches


def _capability(network, gen, q_band):
    """Use a conservative box inside the full piecewise-linear capability curve."""
    pg = gen[["min_p", "max_p"]].to_numpy(dtype=float)
    if not np.isfinite(pg).all() or np.any(np.abs(pg) > 1e100) or np.any(pg[:, 0] > pg[:, 1]):
        raise ValueError("missing or inverted generator active limits")
    qg = gen[["min_q", "max_q"]].to_numpy(dtype=float, copy=True)
    curve = gen.reactive_limits_kind == "CURVE"
    if not gen.reactive_limits_kind.isin(["MIN_MAX", "CURVE"]).all():
        raise ValueError("unsupported reactive capability model")
    if curve.any():
        points = network.get_reactive_capability_curve_points()
        for i in np.flatnonzero(curve):
            table = points.loc[gen.index[i]].sort_values("p")
            p = _values(table, "p")
            if (
                not p.size
                or np.any(np.diff(p) <= 0.0)
                or not np.isfinite(table[["p", "min_q", "max_q"]].to_numpy()).all()
                or np.any(table.min_q > table.max_q)
            ):
                raise ValueError("invalid reactive capability curve")
            lo, hi = pg[i]
            sample = np.r_[lo, p[(p > lo) & (p < hi)], hi]
            qg[i, 0] = np.interp(sample, p, _values(table, "min_q")).max()
            qg[i, 1] = np.interp(sample, p, _values(table, "max_q")).min()
    if q_band is not None:
        qg[:, 0] = np.fmax(qg[:, 0], q_band[0])
        qg[:, 1] = np.fmin(qg[:, 1], q_band[1])
    if not np.isfinite(qg).all() or np.any(np.abs(qg) > 1.0e100):
        raise ValueError("missing reactive limits, provide an explicit reactive_band_mvar")
    if np.any(qg[:, 1] < qg[:, 0]):
        raise ValueError("no common reactive range over generator active limits")
    return pg, qg, int(curve.sum())


def _fixed_transfers(network, index, energized):
    """Fixed AC terminal exchanges from IIDM active-power setpoints, in load sign."""
    lcc = network.get_lcc_converter_stations(attributes=["bus_id", "loss_factor"])
    vsc = network.get_vsc_converter_stations(attributes=["bus_id", "loss_factor"])
    links = network.get_hvdc_lines(all_attributes=True)
    droop = network.get_extensions("hvdcAngleDroopActivePowerControl")
    operator = network.get_extensions("hvdcOperatorActivePowerRange")
    seen = set()
    active = {}
    records = {}
    for link in links.itertuples():
        name = link.Index
        keys = (link.converter_station1_id, link.converter_station2_id)
        if all(k in lcc.index for k in keys):
            stations = lcc
        elif all(k in vsc.index for k in keys):
            stations = vsc
        else:
            raise ValueError("unrecognized or mixed converter types in HVDC pair")
        if not any(stations.loc[k, "bus_id"] in index for k in keys):
            continue
        if (
            not link.connected1
            or not link.connected2
            or any(stations.loc[k, "bus_id"] not in energized for k in keys)
            or keys[0] == keys[1]
            or seen.intersection(keys)
        ):
            raise ValueError("HVDC setpoint requires a single connected converter pair")
        if name in droop.index and droop.loc[name, "enabled"]:
            raise ValueError("HVDC angle droop requires an AC emulation model")
        seen.update(keys)
        if link.converters_mode == "SIDE_1_RECTIFIER_SIDE_2_INVERTER":
            send, receive = keys
            direction = "opr_from_cs1_to_cs2"
        elif link.converters_mode == "SIDE_1_INVERTER_SIDE_2_RECTIFIER":
            receive, send = keys
            direction = "opr_from_cs2_to_cs1"
        else:
            raise ValueError("unsupported HVDC direction")
        limit = link.max_p
        if name in operator.index:
            bound = operator.loc[name, direction]
            if not np.isfinite(bound) or bound < 0.0:
                raise ValueError("invalid directional HVDC limit")
            limit = min(limit, bound)
        a, b = (stations.loc[k, "loss_factor"] / 100.0 for k in (send, receive))
        p = link.target_p
        if (
            not np.isfinite([a, b, p, link.r, link.nominal_v, limit]).all()
            or not 0 <= p <= limit
            or link.r < 0
            or link.nominal_v <= 0
            or not 0 <= a < 1
            or not 0 <= b < 1
        ):
            raise ValueError("invalid HVDC setpoint, rating or loss data")
        dc = p * (1 - a)
        delivered = (dc - link.r * (dc / link.nominal_v) ** 2) * (1 - b)
        if not np.isfinite(delivered) or not 0 <= delivered <= p:
            raise ValueError("invalid HVDC power loss")
        active[send] = p
        active[receive] = -delivered
        records[name] = {
            "rectifier": send,
            "inverter": receive,
            "send_mw": float(p),
            "receive_mw": float(delivered),
        }
    return active, records


def _converter_exchanges(network, kind, equipment, active, q_band):
    """Return fixed load P+jQ and optional voltage-controlling VSC injections."""
    if any(k not in active for k in equipment.index):
        raise ValueError("in-service converter has no supported HVDC pair")
    p = np.asarray([active[k] for k in equipment.index])
    if kind == "lcc_converter_stations":
        full = network.get_lcc_converter_stations(attributes=["power_factor"]).loc[equipment.index]
        pf = np.abs(_values(full, "power_factor"))
        if not np.isfinite(pf).all() or np.any((pf <= 0) | (pf > 1)):
            raise ValueError("invalid LCC power factor")
        return p + 1j * np.abs(p) * np.sqrt(1 - pf**2) / pf, None
    full = network.get_vsc_converter_stations(
        attributes=[
            "reactive_limits_kind",
            "min_q",
            "max_q",
            "regulating",
            "regulation_mode",
            "local_target_q",
            "regulation_value",
            "regulated_element_id",
            "bus_id",
            "q",
        ]
    ).loc[equipment.index]
    caps = full.assign(min_p=-p, max_p=-p)
    _, bounds, _ = _capability(network, caps, q_band)
    enabled = full.regulating.to_numpy(dtype=bool)
    reg = enabled & (full.regulation_mode == "VOLTAGE").to_numpy()
    reactive = enabled & (full.regulation_mode == "REACTIVE_POWER").to_numpy()
    if np.any(enabled & ~(reg | reactive)):
        raise ValueError("unsupported VSC regulation mode")
    if not np.array_equal(full.regulated_element_id[reactive], full.index[reactive]):
        raise ValueError("remote reactive power regulation is unsupported")
    fixed = np.where(reg, 0.0, _values(full, "local_target_q"))
    # IIDM regulation_value is in load convention. Local targets use
    # generator convention, as do the reactive capability limits.
    fixed[reactive] = -_values(full.loc[reactive], "regulation_value")
    if not np.isfinite(fixed).all() or np.any(~reg & ((fixed < bounds[:, 0]) | (fixed > bounds[:, 1]))):
        raise ValueError("VSC reactive setpoint outside limits")
    return p - 1j * fixed, (full[reg], bounds[reg])


def _ratings(network, branches, stars):
    """Get selected permanent constraints in physical units at each terminal."""
    frame = network.get_loading_limits(attributes=["selected", "value"]).reset_index()
    index = {name: j for j, name in enumerate(branches.ids)}
    current = np.full((len(index), 2), np.inf)
    power = np.full_like(current, np.inf)
    active = np.full_like(current, np.inf)
    targets = {"CURRENT": current, "APPARENT_POWER": power, "ACTIVE_POWER": active}
    unrated = 0
    for row in frame.itertuples():
        if not row.selected or row.acceptable_duration != -1:
            continue
        key, terminal = row.element_id, row.side
        if key in stars:
            if terminal not in ("ONE", "TWO", "THREE"):
                raise ValueError("unsupported three-winding transformer terminal")
            k = ("ONE", "TWO", "THREE").index(terminal)
            key, terminal = stars[key]["legs"][k], "ONE"
        if key not in index:
            continue
        if row.type not in targets or terminal not in ("ONE", "TWO"):
            raise ValueError(f"unsupported permanent limit {row.type} on {row.side}")
        if not np.isfinite(row.value) or row.value <= 0.0:
            raise ValueError("invalid permanent terminal limit")
        # Some exports serialize the float32 maximum as an unlimited
        # rating. Squaring it would pollute the IPM thermal rows.
        if row.value >= float(np.finfo(np.float32).max):
            unrated += 1
            continue
        i, side = index[key], int(terminal == "TWO")
        limits = targets[row.type]
        limits[i, side] = min(limits[i, side], row.value)
    return current, power, active, unrated


def _check_load_models(network, selected, collector):
    # PyPowSyBl 1.18 omits the optional load model in get_loads(). Inspect
    # its own typed export so object and file inputs use identical rules.
    xml = network.save_to_string("XIIDM")
    if "zipModel" in xml or "exponentialModel" in xml:
        for load in ElementTree.fromstring(xml).iterfind(".//{*}load"):
            key = load.get("id")
            if key not in selected.index:
                continue
            for child in load:
                kind = child.tag.rsplit("}", 1)[-1]
                if kind in ("zipModel", "exponentialModel"):
                    if collector is None:
                        raise ValueError("unsupported voltage-dependent load model")
                    collector(key, selected.loc[key], kind, child.attrib)


def read_iidm(
    source,
    *,
    synchronous_component: int | None = None,
    base_mva: float = 100.0,
    voltage_band_pu: tuple[float, float] | None = None,
    reactive_band_mvar: tuple[float, float] | None = None,
    control_svcs: bool = True,
    terminal_limits: bool = False,
) -> IidmCase:
    """Load an IIDM network object or a path supported by PyPowSyBl.

    For multiple islands select a component explicitly. Voltage and reactive
    bands are optional additional bounds, intersected with defined limits.
    Converters, batteries and dangling lines use fixed terminal power.
    Voltage-regulating SVCs may supply reactive power within a conservative
    box valid over their bus voltage range. This optimizes their output and
    does not enforce the source regulator setpoint. Set control_svcs=False
    to reproduce fixed terminal measurements for those devices as well.
    For closed branches, permanent current ratings give conservative MVA
    bounds at the lowest permitted voltage. The tightest bound applies at
    both terminals. Pass terminal_limits=True to enforce the individual
    bounds for each closed terminal in a hard solve. A one-ended branch
    can further restrict bus voltage.
    """
    if not isinstance(terminal_limits, bool):
        raise ValueError("terminal_limits must be a boolean")
    case = _read_iidm(
        source,
        synchronous_component=synchronous_component,
        base_mva=base_mva,
        voltage_band_pu=voltage_band_pu,
        reactive_band_mvar=reactive_band_mvar,
        control_svcs=control_svcs,
    )
    return case.with_terminal_limits() if terminal_limits else case


def _read_iidm(
    source,
    *,
    synchronous_component=None,
    base_mva=100.0,
    voltage_band_pu=None,
    reactive_band_mvar=None,
    control_svcs=True,
    load_collector=None,
    hvdc_setpoints=False,
    fix_unbounded_generators=False,
) -> IidmCase:
    if isinstance(source, (Path, str)):
        import pypowsybl as pp

        source = pp.network.load(str(source))
    n = source

    def real(value):
        return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)

    if type(control_svcs) is not bool:
        raise ValueError("control_svcs must be a boolean")
    if n.per_unit or not real(base_mva) or not 0.0 < base_mva < 1e100:
        raise ValueError("use a physical-unit IIDM network and a positive MVA base")
    for band in (voltage_band_pu, reactive_band_mvar):
        if band is not None and (
            np.shape(band) != (2,) or not all(real(v) and abs(v) < 1e100 for v in band) or band[0] > band[1]
        ):
            raise ValueError("invalid operating band")
    if voltage_band_pu is not None and voltage_band_pu[0] <= 0.0:
        raise ValueError("invalid voltage band")
    all_buses = n.get_buses(attributes=["synchronous_component", "voltage_level_id", "v_mag", "v_angle"])
    if synchronous_component is None:
        if all_buses.synchronous_component.nunique() != 1:
            raise ValueError("select one synchronous_component explicitly")
        synchronous_component = int(all_buses.synchronous_component.iloc[0])
    bus = all_buses.loc[all_buses.synchronous_component == synchronous_component]
    idx = bus.index
    if not len(idx):
        raise ValueError("no buses in selected synchronous component")
    windings = n.get_3_windings_transformers(all_attributes=True)
    if n.get_grounds(attributes=["bus_id"]).bus_id.isin(idx).any():
        raise ValueError("unsupported in-service ground")
    if len(n.get_voltage_angle_limits()):
        raise ValueError("unsupported IIDM voltage angle limits")
    levels = n.get_voltage_levels(attributes=["nominal_v", "low_voltage_limit", "high_voltage_limit"]).loc[
        bus.voltage_level_id
    ]
    kv = _values(levels, "nominal_v")
    if not np.isfinite(kv).all() or np.any(kv <= 0.0):
        raise ValueError("invalid nominal voltage")
    vm = levels[["low_voltage_limit", "high_voltage_limit"]].to_numpy(dtype=float) / kv[:, None]
    # Some files give a zero lower bound to indicate no operating floor.
    # Require an explicit positive floor for those buses before solving.
    unbounded_low = np.isnan(vm[:, 0]) | (vm[:, 0] == 0.0)
    if np.any(vm[:, 0] < 0.0) or np.any(vm[:, 1] <= 0.0):
        raise ValueError("invalid source voltage limits")
    if voltage_band_pu is not None:
        vm[:, 0] = np.fmax(vm[:, 0], voltage_band_pu[0])
        vm[:, 1] = np.fmin(vm[:, 1], voltage_band_pu[1])
    if not np.isfinite(vm).all() or np.any(vm <= 0.0):
        raise ValueError("missing voltage limits, supply an explicit voltage_band_pu")
    if np.any(vm[:, 0] > vm[:, 1]):
        raise ValueError("empty voltage interval after applying the operating band")

    modeled = set()

    def injections(kind, *cols):
        table = getattr(n, "get_" + kind)(attributes=["bus_id", *cols])
        active = table.loc[table.bus_id.isin(idx)]
        modeled.update(active.index)
        return active

    base = float(base_mva)
    gen = injections(
        "generators", "p", "q", "target_p", "min_p", "max_p", "min_q", "max_q", "reactive_limits_kind"
    )
    if not len(gen):
        raise ValueError("selected component has no connected generator")
    gb = idx.get_indexer(gen.bus_id)
    pinned = (gen.min_p < -1.0e100) & (gen.max_p > 1.0e100) & fix_unbounded_generators
    if pinned.any():
        gen = gen.copy()
        gen.loc[pinned, "min_p"] = -gen.loc[pinned, "p"]
        gen.loc[pinned, "max_p"] = -gen.loc[pinned, "p"]
        gen.loc[pinned, "target_p"] = -gen.loc[pinned, "p"]
    pg, qg, curve_count = _capability(n, gen, reactive_band_mvar)
    if pinned.any():
        reactive = -_values(gen.loc[pinned], "q")
        if not np.isfinite(reactive).all() or np.any((reactive < qg[pinned, 0]) | (reactive > qg[pinned, 1])):
            raise ValueError("unbounded generator has no valid metered dispatch")
        qg[pinned] = reactive[:, None]
    target = _values(gen, "target_p")
    if not np.isfinite(target).all() or np.any(np.abs(target) > 1e100):
        raise ValueError("invalid target active power")
    gen_ids = gen.index.to_numpy()
    source_gen = -_complex(gen, "p", "q")
    svc_limits = np.empty((0, 2))
    slack = int(np.argmax(np.bincount(gb, weights=pg[:, 1] - pg[:, 0], minlength=len(idx))))
    demand = np.zeros(len(idx), dtype=complex)
    measured = np.zeros_like(demand)
    fixed_devices = {}
    exchanges, links = _fixed_transfers(n, idx, all_buses.index) if hvdc_setpoints else ({}, {})
    vsc_regulators = []
    tie_branches = None
    for kind in (
        "loads",
        "batteries",
        "boundary_lines",
        "vsc_converter_stations",
        "lcc_converter_stations",
        "static_var_compensators",
    ):
        extra = {
            "loads": ["p0", "q0"],
            "boundary_lines": ["paired"],
            "static_var_compensators": ["regulating", "regulation_mode", "b_min", "b_max"],
        }.get(kind, [])
        equipment = injections(kind, "p", "q", *extra)
        if not len(equipment):
            continue
        if kind == "boundary_lines":
            ties = n.get_tie_lines(attributes=["boundary_line1_id", "boundary_line2_id"])
            paired = equipment.index.isin(ties.to_numpy().ravel())
            if not np.array_equal(equipment.paired, paired):
                raise ValueError("inconsistent tie line membership")
            if paired.any():
                tie_branches = _tie_branches(n, idx, equipment[paired])
                equipment = equipment[~paired]
        if control_svcs and kind == "static_var_compensators":
            regulate = equipment.regulating & (equipment.regulation_mode == "VOLTAGE")
            svc = equipment.loc[regulate]
            equipment = equipment.loc[~regulate]
            if len(svc):
                locations = idx.get_indexer(svc.bus_id)
                svc_limits = svc[["b_min", "b_max"]].to_numpy(dtype=float)
                if (
                    not np.isfinite(svc_limits).all()
                    or np.any(np.abs(svc_limits) > 1e100)
                    or np.any(svc_limits[:, 0] > svc_limits[:, 1])
                ):
                    raise ValueError("invalid SVC susceptance limits")
                # The intersection at both voltage endpoints is a sufficient
                # box for every intermediate voltage, including unipolar SVCs.
                v2 = (kv[locations, None] * vm[locations]) ** 2
                lower = np.max(svc_limits[:, 0, None] * v2, axis=1)
                upper = np.min(svc_limits[:, 1, None] * v2, axis=1)
                if np.any(lower > upper):
                    raise ValueError("empty voltage-independent SVC capability")
                p = _values(svc, "p")
                if not np.isfinite(p).all():
                    raise ValueError("missing SVC terminal active power")
                np.add.at(measured, locations, p)
                np.add.at(demand, locations, p)
                gb = np.r_[gb, locations]
                pg = np.vstack((pg, np.zeros((len(svc), 2))))
                qg = np.vstack((qg, np.column_stack((lower, upper))))
                target = np.r_[target, np.zeros(len(svc))]
                gen_ids = np.concatenate((gen_ids, svc.index.to_numpy()))
                source_gen = np.r_[source_gen, -1j * _values(svc, "q")]
        power = _complex(equipment, "p", "q")
        observation = power
        if hvdc_setpoints and kind in ("lcc_converter_stations", "vsc_converter_stations"):
            power, controls = _converter_exchanges(n, kind, equipment, exchanges, reactive_band_mvar)
            if controls is not None:
                vsc, ranges = controls
                vsc_regulators = list(vsc.index)
                observation = observation.copy()
                observation.imag[equipment.index.isin(vsc.index)] = 0.0
                gb = np.r_[gb, idx.get_indexer(vsc.bus_id)]
                pg = np.vstack((pg, np.zeros_like(ranges)))
                qg = np.vstack((qg, ranges))
                target = np.r_[target, np.zeros(len(vsc))]
                gen_ids = np.concatenate((gen_ids, vsc.index.to_numpy()))
                source_gen = np.r_[source_gen, -1j * _values(vsc, "q")]
        np.add.at(measured, idx.get_indexer(equipment.bus_id), observation)
        if kind == "loads":
            _check_load_models(n, equipment, load_collector)
            # The state-variable profile can have zero or stale terminal
            # measurements even with valid steady-state load setpoints.
            power = _complex(equipment, "p0", "q0")
        if not np.isfinite(power).all():
            raise ValueError(f"missing terminal measurements for {kind}")
        np.add.at(demand, idx.get_indexer(equipment.bus_id), power)
        fixed_devices[kind] = len(equipment)
    shunts = injections("shunt_compensators", "g", "b")
    y = np.zeros(len(idx), dtype=complex)
    np.add.at(y, idx.get_indexer(shunts.bus_id), _complex(shunts, "g", "b"))

    voltage = _values(bus, "v_mag") * np.exp(1j * np.deg2rad(_values(bus, "v_angle")))
    legs, stars, internal = _transformer_stars(windings, idx, kv, vm, voltage)
    bus_ids = idx.to_numpy()
    if internal:
        # The star has no injection or physical voltage limit. Keep a
        # numerical floor for the polar variables and reject an active bound.
        labels, rated, upper, phasors = zip(*internal)
        bus_ids = np.concatenate((bus_ids, labels))
        kv = np.r_[kv, np.asarray(rated)]
        vm = np.vstack((vm, np.column_stack((np.full(len(internal), 1.0e-4), upper))))
        voltage = np.r_[voltage, np.asarray(phasors)]
        demand, measured, y = (np.pad(a, (0, len(internal))) for a in (demand, measured, y))
        modeled.update(stars)
    branches = _branches(n, idx, tie_branches, legs)
    # The injection table omits some AC terminals, including converters
    # connected to explicit IIDM DC nodes. Reconcile against all live
    # terminals so a newer equipment type cannot disappear from KCL.
    terminals = n.get_terminals(attributes=["bus_id"])
    unknown = set(terminals.index[terminals.bus_id.isin(idx)]).difference(modeled, branches.ids)
    if unknown:
        # Busbar sections label a node in the bus view and draw no power.
        unknown.difference_update(n.get_busbar_sections().index)
        if unknown:
            raise ValueError(f"unsupported in-service AC terminal on {min(unknown)!r}")
    current, power, active, unrated = _ratings(n, branches, stars)
    opened, live_bus, equiv = branches.open_shunts()
    y_net = y.copy()
    np.add.at(y_net, live_bus, equiv)
    # A one-ended branch draws S = |V|^2 conj(Yeq). Enforce its live-end
    # limits directly as voltage upper bounds.
    if len(live_bus):
        side = (branches.fr[opened] < 0).astype(int)
        magnitude = np.abs(equiv)
        with np.errstate(divide="ignore"):
            vmax = np.minimum(
                np.sqrt(power[opened, side] / magnitude),
                np.sqrt(3.0) * current[opened, side] / (1000.0 * magnitude),
            )
            vmax = np.minimum(vmax, np.sqrt(active[opened, side] / np.abs(equiv.real)))
        np.minimum.at(vm[:, 1], live_bus, vmax / kv[live_bus])
        if np.any(vm[:, 0] > vm[:, 1]):
            raise ValueError("empty voltage interval after applying one-ended branch ratings")
    closed = ~opened
    f, t = branches.fr[closed], branches.to[closed]
    zbase = kv[t] ** 2 / base
    ratio = branches.ratio[closed]
    # The native thermal bound is common to both ends. The lower voltage
    # gives a sufficient MVA bound for a permanent current rating.
    terminal = np.column_stack((f, t))
    mva = np.sqrt(3.0) * (vm[:, 0] * kv)[terminal] * current[closed] / 1000.0
    # |P| <= |S|. An active-only rating is a sufficient inner MVA
    # constraint but cannot bound apparent power in an infeasibility test.
    rating = np.minimum(np.minimum(mva, power[closed]), active[closed]).min(axis=1)
    if np.any(rating <= 0.0):
        raise ValueError("invalid terminal thermal limit")
    costs = np.column_stack((np.full(len(gb), base**2), -2.0 * base * target, target**2))
    grid = Grid.from_pi(
        name=str(n.id),
        base_mva=base,
        slack=slack,
        shunt=y_net * kv**2 / base,
        vm=vm,
        generator_bus=gb,
        pg=pg / base,
        qg=qg / base,
        costs=costs,
        fr=f,
        to=t,
        impedance=branches.z[closed] / zbase,
        y_fr=branches.y1[closed] * zbase,
        y_to=branches.y2[closed] * zbase,
        tap=kv[t] / (kv[f] * np.abs(ratio)),
        shift=-np.angle(ratio),
        rate=np.where(np.isfinite(rating), rating / base, 0.0),
    )
    bounds = np.tile([-4.0 * np.pi * grid.nb, 4.0 * np.pi * grid.nb], (grid.ne, 1))
    assumptions = {
        "metered_generation": list(gen.index[pinned]),
        "hvdc_setpoints": links,
        "voltage_regulating_vscs": vsc_regulators,
        "paired_ac_tie_lines": 0 if tie_branches is None else len(tie_branches[0]),
        "synchronous_component": int(synchronous_component),
        "omitted_buses": len(all_buses) - len(idx),
        "transformer_stars": stars,
        "fixed_devices": fixed_devices,
        "voltage_regulating_svcs": len(svc_limits),
        "unlimited_rating_sentinels": unrated,
        "open_branches": int(opened.sum()),
        "curve_boxes": curve_count,
        "voltage_band_pu": None if voltage_band_pu is None else tuple(map(float, voltage_band_pu)),
        "buses_without_voltage_floor": int(unbounded_low.sum()),
        "reactive_band_mvar": None if reactive_band_mvar is None else tuple(map(float, reactive_band_mvar)),
        "current_ratings": int(np.isfinite(current).sum()),
        "active_ratings": int(np.isfinite(active).sum()),
        "thermal_model": "symmetric minimum of terminal MVA, absolute MW and current at lower voltage",
    }
    return IidmCase(
        grid,
        bounds,
        np.r_[demand.real, demand.imag] / base,
        bus_ids,
        gen_ids,
        branches,
        kv,
        y,
        target,
        current,
        power,
        active,
        voltage,
        source_gen,
        measured,
        svc_limits,
        assumptions,
    )


@dataclass
class BreakerTrial:
    """An offline counterfactual. No operation is sent to a grid or a source file."""

    breaker_id: str
    open: bool
    reason: str
    case: IidmCase | None = None
    solution: dict | None = None
    rejected: str | None = None


@dataclass
class SwitchingStudy:
    base: IidmCase
    original: dict
    diagnostic: dict | None
    trials: list[BreakerTrial]

    @property
    def best_trial(self):
        feasible = [t for t in self.trials if t.solution is not None and t.solution["ok"]]
        return min(feasible, key=lambda t: t.solution["output"]["squared_redispatch_mw2"], default=None)


def _switch_candidates(network, case, diagnostic):
    """Propose one physical breaker change for a local conflict at a time."""
    switches = network.get_switches(all_attributes=True)
    physical = switches.loc[(switches.kind == "BREAKER") & ~switches.fictitious]
    branches = case.branches
    grid = case.grid
    # A leaf with exactly zero demand, no generating device and a voltage
    # contradiction can be de-energized at the opposite terminal. Require
    # the actual breaker next to that branch in the node/breaker model.
    branch_table = network.get_branches(all_attributes=True)
    for conflict in case.radial_voltage_conflicts():
        leaf = conflict["leaf"]
        i = np.flatnonzero(case.bus_ids == leaf)[0]
        if case.demand[i] != 0.0 or case.demand[grid.nb + i] != 0.0:
            continue
        j = np.flatnonzero(
            ((branches.fr == i) | (branches.to == i)) & (branches.fr >= 0) & (branches.to >= 0)
        )[0]
        if branches.ids[j] not in branch_table.index:
            # A paired boundary or synthetic leg has no direct breaker
            # mapping in this two-terminal branch table.
            continue
        row = branch_table.loc[branches.ids[j]]
        side = 2 if row.bus1_id == leaf else 1
        node = row[f"node{side}"]
        if node < 0:
            continue
        level = row[f"voltage_level{side}_id"]
        adjacent = (physical.node1 == node) | (physical.node2 == node)
        for key in physical.index[~physical.open & (physical.voltage_level_id == level) & adjacent]:
            yield BreakerTrial(key, True, "unloaded radial voltage conflict")

    if not diagnostic["diagnostic_ok"]:
        return
    # Only join bus sections already energized in the selected synchronous
    # component and adjacent to an overloaded terminal. Reimport the entire
    # bus view after closing, since bus identifiers can change on a merge.
    out = diagnostic["output"]
    excess = (out["branch_current_a"] > case.current_limit_a + 1e-3) | (
        np.abs(out["branch_mva"]) > case.apparent_limit_mva + 1e-4
    )
    excess |= np.abs(out["branch_mva"].real) > case.active_limit_mw + 1e-4
    affected = excess.any(axis=1)
    if not affected.any():
        return
    live = np.r_[branches.fr[affected], branches.to[affected]]
    ends = set(case.bus_ids[live[live >= 0]])
    component = set(case.bus_ids)
    view = network.get_bus_breaker_view_buses(attributes=["bus_id"]).bus_id
    for row in physical.loc[physical.open].itertuples():
        a = view.get(row.bus_breaker_bus1_id)
        b = view.get(row.bus_breaker_bus2_id)
        if a != b and a in component and b in component and (a in ends or b in ends):
            yield BreakerTrial(row.Index, False, "terminal overload")


def _connected_injections(network, case):
    table = network.get_injections(attributes=["type", "bus_id"])
    # IIDM includes busbar sections in get_injections(). They represent
    # topology and have no load or generation to preserve.
    active = table.loc[table.bus_id.isin(case.bus_ids) & (table.type != "BUSBAR_SECTION")]
    return set(zip(active.index, active.type))


def study_switching(path, *, max_trials=8, tol=1e-7, max_steps=240, **options) -> SwitchingStudy:
    """Screen individual breakers on a private copy of an offline IIDM file.

    Rebuild the electrical model after every hypothetical change. Require
    identical in-service injections and a fresh hard AC solution. This is a
    static study only. It cannot establish operational switching safety,
    protection coordination, N-1 security or transient stability.
    """
    import pypowsybl as pp

    if not isinstance(path, (str, Path)) or type(max_trials) is not int or max_trials < 0:
        raise ValueError("supply an offline file and a nonnegative trial count")
    network = pp.network.load(str(path))
    base = read_iidm(network, **options)
    study = SwitchingStudy(base, base.solve(tol=tol, max_steps=max_steps), None, [])
    if study.original["ok"] or not max_trials:
        return study
    study.diagnostic = base.diagnose(tol=tol, max_steps=max_steps)
    before = _connected_injections(network, base)
    seen = set()
    original = network.get_working_variant_id()
    trial_id = "native-grid-offline"
    while trial_id in network.get_variant_ids():
        trial_id += "_"
    for trial in _switch_candidates(network, base, study.diagnostic):
        if trial.breaker_id in seen:
            continue
        if len(study.trials) >= max_trials:
            break
        seen.add(trial.breaker_id)
        study.trials.append(trial)
        network.clone_variant(original, trial_id)
        try:
            network.set_working_variant(trial_id)
            network.update_switches(id=trial.breaker_id, open=trial.open)
            case = read_iidm(network, **options)
            if _connected_injections(network, case) != before:
                trial.rejected = "changed connected injections"
                continue
            trial.case = case
            trial.solution = case.solve(tol=tol, max_steps=max_steps)
            if not trial.solution["ok"]:
                trial.rejected = "hard AC solve failed"
        except (ValueError, pp.PyPowsyblError) as error:
            trial.rejected = str(error)
        finally:
            network.set_working_variant(original)
            network.remove_variant(trial_id)
    return study
