# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Literal MATPOWER v2 AC-OPF cases, in original row order and engineering units.

Read only the case data. Never run MATLAB or translate executable expressions.
The Rust OPF uses per-unit data and radians internally. All indices into a source
table are zero based. External bus numbers are kept verbatim.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .api import Grid, OpfPoint, OpfSolver, OtsAnalyzer, audit_ac_opf

_HEADER = re.compile(r"\s*function\s+mpc\s*=\s*(\w+)(?:[ \t]*\([ \t]*\))?[ \t]*;?(?=\n|\Z)")
_ASSIGN = re.compile(r"\s*mpc\.(\w+)\s*=\s*")
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?\Z", re.ASCII)
_STRING = r"'(?:[^'\n]|'')*'"
_COMMENT = re.compile(_STRING + r"|%[^\n]*|\.\.\.[^\n]*\n")
_TABLES = frozenset(("bus", "gen", "branch", "gencost"))
_LABELS = frozenset(("bus_name", "gentype", "genfuel"))


def _number(value: str) -> float:
    if _NUMBER.fullmatch(value) is None:
        raise ValueError(f"expected a real MATPOWER literal, got {value[:48]!r}")
    x = float(value.replace("D", "E").replace("d", "e"))
    if not np.isfinite(x):
        raise ValueError("nonfinite MATPOWER value")
    return x


def _matrix(body: str, field: str) -> np.ndarray:
    rows = []
    for row in re.split(r"[;\n]", body):
        if not row.strip():
            continue
        if re.search(r"^\s*,|,\s*,", row):
            raise ValueError(f"missing element in mpc.{field}")
        values = [_number(v) for v in row.replace(",", " ").split()]
        if rows and len(values) != len(rows[0]):
            raise ValueError(f"ragged mpc.{field} data")
        rows.append(values)
    return np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 0))


def _literal_case(data: bytes) -> dict[str, Any]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Keep MATLAB strings intact, including embedded percent signs and doubled quotes.
    def strip(match):
        token = match[0]
        if token.startswith("'"):
            return token
        return " " if token.startswith("...") else ""

    text = _COMMENT.sub(strip, text)
    header = _HEADER.match(text)
    if header is None:
        raise ValueError("expected a MATPOWER function returning mpc")
    pos = header.end()
    tables: dict[str, Any] = {}
    while True:
        match = _ASSIGN.match(text, pos)
        if match is None:
            if text[pos:].strip() in ("", "end", "end;"):
                break
            raise ValueError(f"expected a literal mpc assignment near {text[pos : pos + 48]!r}")
        key = match[1]
        if key in tables:
            raise ValueError(f"duplicate mpc.{key} assignment")
        pos = match.end()
        if key in _TABLES or key == "areas":
            end = text.find("]", pos)
            if text[pos : pos + 1] != "[" or end < 0:
                raise ValueError(f"expected a numeric matrix in mpc.{key}")
            value = _matrix(text[pos + 1 : end], key)
            pos = end + 1
        elif key in _LABELS:
            match = re.compile(r"\{((?:" + _STRING + r"|[\s;,])*)\}").match(text, pos)
            if match is None:
                raise ValueError(f"expected literal strings in mpc.{key}")
            value = tuple(s[1:-1].replace("''", "'") for s in re.findall(_STRING, match[1]))
            pos = match.end()
        elif key in ("version", "baseMVA"):
            match = re.compile(r"([^;\n]+)").match(text, pos)
            if match is None:
                raise ValueError(f"missing mpc.{key}")
            value = match[1].strip()
            if key == "version":
                if value not in ("'2'", '"2"', "2"):
                    raise ValueError("only MATPOWER version 2 is supported")
            else:
                value = _number(value)
            pos = match.end()
        else:
            raise ValueError(f"unsupported MATPOWER extension mpc.{key}")
        tables[key] = value
        term = re.compile(r"[ \t]*(?:;|\n|\Z)").match(text, pos)
        if term is None:
            raise ValueError(f"unexpected expression following mpc.{key}")
        pos = term.end()
    missing = (_TABLES | {"version", "baseMVA"}) - tables.keys()
    if missing:
        raise ValueError(f"missing MATPOWER fields {sorted(missing)}")
    return tables


def _integer(values: np.ndarray, field: str, *, positive=False) -> np.ndarray:
    if (
        np.any(values != np.floor(values))
        or np.any(np.abs(values) > 2**53 - 1)
        or (positive and np.any(values <= 0))
    ):
        raise ValueError(f"invalid integer in {field}")
    return values.astype(np.int64)


def _cost_curve(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return MW breakpoints and a polynomial or piecewise-linear ordinates."""
    model, n = _integer(row[[0, 3]], "gencost model and count")
    if model == 2 and 1 <= n <= 3 and row.size >= 4 + n:
        poly = np.pad(row[4 : 4 + n], (3 - n, 0))
        if poly[0] < 0.0:
            raise ValueError("nonconvex quadratic gencost")
        return np.empty(0), poly
    if model == 1 and n >= 2 and row.size >= 4 + 2 * n:
        p = row[4 : 4 + 2 * n : 2]
        c = row[5 : 4 + 2 * n : 2]
        if np.any(np.diff(p) <= 0.0):
            raise ValueError("gencost breakpoints must increase strictly")
        slopes = np.diff(c) / np.diff(p)
        size = np.maximum(np.abs(slopes[:-1]), np.abs(slopes[1:]))
        if not np.isfinite(slopes).all() or np.any(np.diff(slopes) < -1e-12 * size):
            raise ValueError("nonconvex piecewise-linear gencost")
        return p, c
    raise ValueError("invalid or unsupported gencost model, count or coefficients")


def _evaluate_cost(curve: tuple[np.ndarray, np.ndarray], mw: float) -> float:
    p, c = curve
    if p.size == 0:
        return float((c[0] * mw + c[1]) * mw + c[2])
    k = min(max(int(np.searchsorted(p, mw)) - 1, 0), len(p) - 2)
    return float(c[k] + (mw - p[k]) * (c[k + 1] - c[k]) / (p[k + 1] - p[k]))


def _generator_slots(units: np.ndarray, curves, base: float):
    """Expand a convex piecewise-linear bid into co-located linear increments.

    Only the first slot provides reactive capability. Clip segment widths to
    [Pmin, Pmax] and extend the endpoint slopes if the stated limits go beyond
    the bid. Include the intercept at Pmin for absolute objective comparisons.
    """
    pg, qg, poly, owner = [], [], [], []
    for j, (unit, curve) in enumerate(zip(units, curves)):
        lower, upper = unit[9], unit[8]
        p, c = curve
        if not p.size:
            pg.append((lower, upper))
            qg.append((unit[4], unit[3]))
            poly.append(c)
            owner.append(j)
            continue
        edges = np.r_[lower, p[(p > lower) & (p < upper)], upper]
        origin = _evaluate_cost(curve, lower)
        for k, (a, b) in enumerate(itertools.pairwise(edges)):
            segment = int(np.clip(np.searchsorted(p, a, side="right") - 1, 0, len(p) - 2))
            slope = (c[segment + 1] - c[segment]) / (p[segment + 1] - p[segment])
            owner.append(j)
            pg.append((a, b) if k == 0 else (0.0, b - a))
            qg.append((unit[4], unit[3]) if k == 0 else (0.0, 0.0))
            poly.append((0.0, slope, origin - slope * lower if k == 0 else 0.0))
    return (
        np.asarray(pg) / base,
        np.asarray(qg) / base,
        np.asarray(poly) * [base**2, base, 1.0],
        np.asarray(owner, dtype=np.int64),
    )


@dataclass(frozen=True)
class BusSensitivity:
    """Local responses to additional demand at the same bus."""

    d_vm_d_mvar: float
    d_lmp_d_mw: float


@dataclass(frozen=True)
class LineSensitivity:
    """Local cost derivatives for a common MVA rating and admittance scaling."""

    row: int
    from_bus: int
    to_bus: int
    d_cost_d_mva: float
    switching_curvature: float
    predicted_delta_cost: float
    is_bridge: bool
    d_cost_d_admittance_scale: float = float("nan")


@dataclass(frozen=True)
class MatpowerSensitivities:
    """Bus numbers and zero-based original branch rows, in engineering units."""

    buses: dict[int, BusSensitivity]
    lines: dict[int, LineSensitivity]
    ranked_openings: tuple[LineSensitivity, ...]

    def line(self, from_bus: int, to_bus: int) -> LineSensitivity:
        """Find a circuit in either direction. Resolve parallel lines by their source row."""
        hits = [line for line in self.lines.values()
                if (line.from_bus, line.to_bus) in ((from_bus, to_bus), (to_bus, from_bus))]
        if not hits:
            raise KeyError(f"no in-service line between buses {from_bus} and {to_bus}")
        if len(hits) > 1:
            rows = [line.row for line in hits]
            raise ValueError(f"parallel circuits at rows {rows}, use lines[row] to select one")
        return hits[0]


@dataclass
class MatpowerCase:
    """Single connected AC network with mappings into the external case tables."""

    grid: Grid
    bounds: np.ndarray
    demand: np.ndarray
    bus: np.ndarray
    gen: np.ndarray
    branch: np.ndarray
    gencost: np.ndarray
    bus_rows: np.ndarray
    gen_rows: np.ndarray
    branch_rows: np.ndarray
    slot_owner: np.ndarray
    labels: dict[str, tuple[str, ...]]
    formulation: str

    def _pi(self) -> np.ndarray:
        lines = self.branch[self.branch_rows]
        if (
            not np.isfinite(lines[:, [2, 3, 4, 5, 8, 9]]).all()
            or np.any(lines[:, 5] < 0)
            or np.any(lines[:, 8] < 0)
            or np.any((lines[:, 2] == 0) & (lines[:, 3] == 0))
        ):
            raise ValueError("invalid MATPOWER branch data")
        rate = lines[:, 5] / self.grid.base_mva
        return np.ascontiguousarray(
            np.column_stack((lines[:, 2:5], lines[:, 8:10], np.where(rate > 0, rate**2, np.inf))),
            dtype=np.float64,
        )

    def audit(self, point: OpfPoint, *, tol=1e-7) -> dict[str, Any]:
        """Check stationarity and feasibility directly from the original pi data."""
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be positive and finite")
        for name, length in OpfPoint.vector_lengths(self.grid).items():
            value = getattr(point, name)
            if np.shape(value) != (length,) or not np.isfinite(value).all():
                raise ValueError("invalid primal or dual vector for MATPOWER audit")
        return audit_ac_opf(self.grid, point, self.demand, self.bounds, tol=tol, _pi=self._pi())

    def solve(self, *, tol=1e-7, max_steps=240) -> dict[str, Any]:
        """Check the requested KKT tolerance and reconstruct all original-unit flows.

        For tighter tolerances than 1e-7 a hard AC solve seeds a bounded
        sequence of refinement attempts. max_steps caps each IPM call.
        """
        if (
            not np.isfinite(tol)
            or tol <= 0
            or not isinstance(max_steps, int)
            or isinstance(max_steps, bool)
            or max_steps <= 0
        ):
            raise ValueError("tol must be positive and finite and max_steps a positive integer")
        solver = OpfSolver(self.grid, self.bounds)
        if tol < 1e-7:
            result = solver._solve_precise(self.demand, tol, max_steps, self._pi())
        else:
            result = solver.solve(self.demand, tol=tol, max_steps=max_steps)
        if not result["ok"] or result["point"] is None:
            return dict(result, ok=False, point=None, output=None)
        if not (result["audit"]["kkt"] < tol and result["audit"]["ineq"] < tol):
            return dict(
                result,
                ok=False,
                point=None,
                output=None,
                reason="audited residual did not meet the requested tolerance",
            )
        output = self.export(result["point"])
        audit = result["audit"]
        if not self.accepts(output, audit):
            return dict(
                result, ok=False, point=None, output=None, reason="solution failed the source-unit checks"
            )
        return dict(result, ok=True, output=output)

    def sensitivities(self, point: OpfPoint | Mapping[str, Any]) -> MatpowerSensitivities:
        """Evaluate a converged dispatch once, keyed by the original in-service equipment.

        Accepts either an ``OpfPoint`` or the result dict returned by ``case.solve()``.
        Voltage is per unit per Mvar, price is marginal cost per MW
        differentiated in MW, and the line rating derivative is cost
        per MVA. Undefined responses are NaN. Opening costs are local
        second-order estimates meant as a shortlist to re-solve.
        """
        if isinstance(point, Mapping):
            if "point" not in point:
                raise TypeError("sensitivities expect an OpfPoint or a solve() result dict containing 'point'")
            if "ok" in point and not point["ok"]:
                raise ValueError("sensitivities require a converged AC-OPF point")
            point = point["point"]
        if point is None:
            raise ValueError("sensitivities require a converged AC-OPF point")
        if not isinstance(point, OpfPoint):
            raise TypeError(
                f"sensitivities expect an OpfPoint or a solve() result dict, got {type(point).__name__}"
            )
        analyzer = OtsAnalyzer(self.grid)
        if not hasattr(analyzer.lib, "ng_ots_second_order_with_rating"):
            raise RuntimeError("case sensitivities require native-hsl with line rating support")
        s = analyzer.second_order_sensitivity(point, self.demand, self.bounds)
        base = self.grid.base_mva
        buses = {
            int(self.bus[row, 0]): BusSensitivity(float(q), float(p))
            for row, q, p in zip(self.bus_rows, s["d_vm_d_q"]/base, s["d_lmp_d_p"]/base**2)
        }
        lines = {
            int(row): LineSensitivity(
                int(row), int(self.branch[row, 0]), int(self.branch[row, 1]),
                float(s["d_cost_d_rate"][k]/base), float(s["curvature"][k]),
                float(s["predicted_delta_cost"][k]), bool(s["is_bridge"][k]),
                d_cost_d_admittance_scale=float(s["g_adm"][k]),
            )
            for k, row in enumerate(self.branch_rows)
        }
        ranked = tuple(lines[int(self.branch_rows[k])] for k in s["ranking"])
        return MatpowerSensitivities(buses, lines, ranked)

    @staticmethod
    def accepts(output, audit):
        """Reconcile the source-unit objective and constraints with the native audit."""
        return bool(
            audit["ok"]
            and output["max_violation_pu"] <= 1e-5
            and abs(output["objective"] - audit["cost"])
            <= 1e-5 * max(1.0, abs(output["objective"]), abs(audit["cost"]))
        )

    def export(self, point: OpfPoint) -> dict[str, Any]:
        """Return source-order tables, both terminal flows and original-model residuals.

        Reconstruct branch currents from series impedance, shunts and complex
        taps in the source file, independent of the normalized grid admittances.
        Only the input columns and PF/QF/PT/QT are exported. Dropped generators
        and branches have zero injection or flow, isolated bus rows are unchanged.
        """
        grid, base = self.grid, self.grid.base_mva
        if point.x.shape != (2 * (grid.nb + grid.ng),) or not np.isfinite(point.x).all():
            raise ValueError("invalid MATPOWER operating point")
        vm, va, pg, qg = np.split(point.x, [grid.nb, 2 * grid.nb, 2 * grid.nb + grid.ng])
        bus = self.bus[:, :13].copy()
        gen = self.gen[:, :21].copy()
        branch = np.zeros((len(self.branch), 17))
        branch[:, :13] = self.branch[:, :13]
        bi, gi, li = self.bus_rows, self.gen_rows, self.branch_rows
        gbus = {int(number): i for i, number in enumerate(bus[:, 0])}
        slack = bi[grid.slack_idx[0]]
        bus[bi, 7] = vm
        bus[bi, 8] = np.rad2deg(va) + self.bus[slack, 8]
        gen[:, 1:3] = 0.0
        np.add.at(gen[:, 1], gi[self.slot_owner], pg * base)
        np.add.at(gen[:, 2], gi[self.slot_owner], qg * base)
        f, t, g = (
            np.array([gbus[int(v)] for v in column], dtype=int)
            for column in (branch[li, 0], branch[li, 1], gen[gi, 0])
        )
        gen[gi, 5] = bus[g, 7]
        voltage = bus[:, 7] * np.exp(1j * np.deg2rad(bus[:, 8]))
        lines = branch[li]
        tap = np.where(lines[:, 8] == 0.0, 1.0, lines[:, 8]) * np.exp(1j * np.deg2rad(lines[:, 9]))
        vf, vt = voltage[f] / tap, voltage[t]
        current = (vf - vt) / (lines[:, 2] + 1j * lines[:, 3])
        half = 0.5j * lines[:, 4]
        sf = base * vf * np.conj(current + half * vf)
        st = base * vt * np.conj(-current + half * vt)
        branch[li, 13:17] = np.column_stack((sf.real, sf.imag, st.real, st.imag))
        net = -(bus[:, 2] + 1j * bus[:, 3]) - (bus[:, 4] - 1j * bus[:, 5]) * bus[:, 7] ** 2
        np.add.at(net, g, gen[gi, 1] + 1j * gen[gi, 2])
        np.add.at(net, f, -sf)
        np.add.at(net, t, -st)
        mismatch = float(np.max(np.abs(net[bi])))
        overload = np.where(lines[:, 5] > 0.0, np.maximum(np.abs(sf), np.abs(st)) - lines[:, 5], 0.0)
        angle = np.deg2rad(bus[f, 8] - bus[t, 8])
        limits = _angle_limits(lines[:, 11:13])
        losses = float(np.sum(sf.real + st.real))
        objective = sum(_evaluate_cost(_cost_curve(self.gencost[i]), gen[i, 1]) for i in gi)
        violation = max(
            mismatch / base,
            float(overload.max(initial=0.0)) / base,
            float((gen[gi, 1] - gen[gi, 8]).max()) / base,
            float((gen[gi, 9] - gen[gi, 1]).max()) / base,
            float((gen[gi, 2] - gen[gi, 3]).max()) / base,
            float((gen[gi, 4] - gen[gi, 2]).max()) / base,
            float((vm - bus[bi, 11]).max()),
            float((bus[bi, 12] - vm).max()),
            float((angle - limits[:, 1]).max()),
            float((limits[:, 0] - angle).max()),
            abs(float(va[grid.slack_idx[0]])),
        )
        if not np.isfinite([violation, objective, losses]).all():
            raise ValueError("nonfinite external MATPOWER solution")
        return {
            "baseMVA": base,
            "bus": bus,
            "gen": gen,
            "branch": branch,
            "objective": objective,
            "max_mismatch_mva": mismatch,
            "max_violation_pu": violation,
            "branch_losses_mw": losses,
        }


def _angle_limits(degrees: np.ndarray) -> np.ndarray:
    if np.any(degrees[:, 0] > degrees[:, 1]):
        raise ValueError("inverted branch angle bounds")
    # MATPOWER makeAang drops an unrestricted pair. In a retained row,
    # equality at either +/-360 stays finite (lang < -360, uang > 360).
    limits = np.deg2rad(degrees)
    off = (degrees == 0.0).all(axis=1) | ((degrees[:, 0] <= -360.0) & (degrees[:, 1] >= 360.0))
    limits[off | (degrees[:, 0] < -360.0), 0] = -np.inf
    limits[off | (degrees[:, 1] > 360.0), 1] = np.inf
    return limits


def read_matpower(
    path_or_bytes: Path | str | bytes, *, formulation: Literal["matpower", "pglib"] = "matpower"
) -> MatpowerCase:
    """Parse a literal MATPOWER v2 AC-OPF file without executing any of it.

    Supports polynomial costs through degree two, convex piecewise-linear
    costs and taps with phase shifts. Rejects unsupported OPF extensions.
    Select "pglib" to use the independent P/Q bounds of PGLib-OPF Model 1
    for negative generators. MATPOWER dispatchable loads impose an extra
    fixed power factor constraint which the native solver cannot represent.
    """
    if formulation not in ("matpower", "pglib"):
        raise ValueError("formulation must be matpower or pglib")
    if isinstance(path_or_bytes, bytes):
        data, name = path_or_bytes, "memory_case"
    else:
        path = Path(path_or_bytes)
        data, name = path.read_bytes(), path.stem
    tables = _literal_case(data)
    base = tables["baseMVA"]
    if base <= 0.0:
        raise ValueError("baseMVA must be positive")
    for field, required in (("bus", 13), ("gen", 10), ("branch", 13), ("gencost", 5)):
        if tables[field].shape[1] < required:
            raise ValueError(f"mpc.{field} requires at least {required} columns")
    b, g, l, costs = (tables[key] for key in ("bus", "gen", "branch", "gencost"))
    if len(costs) != len(g):
        raise ValueError("expected one active-power gencost per generator, reactive costs unsupported")
    labels = {key: tables[key] for key in _LABELS if key in tables}
    for key, names in labels.items():
        if len(names) != (len(b) if key == "bus_name" else len(g)):
            raise ValueError(f"wrong number of mpc.{key} labels")
    ids = _integer(b[:, 0], "bus number", positive=True)
    if np.unique(ids).size != len(ids):
        raise ValueError("duplicate bus number")
    if not np.isin(b[:, 1], [1.0, 2.0, 3.0, 4.0]).all():
        raise ValueError("invalid bus type")
    if not np.isin(l[:, 10], [0.0, 1.0]).all():
        raise ValueError("invalid branch status")
    bi = np.flatnonzero(b[:, 1] != 4)
    indices = dict.fromkeys(ids, -1)
    indices.update({number: j for j, number in enumerate(ids[bi])})

    def lookup(column):
        keys = _integer(column, "bus reference", positive=True)
        try:
            return np.array([indices[key] for key in keys], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"unknown bus number {int(exc.args[0])}") from None

    gb, fr, to = lookup(g[:, 0]), lookup(l[:, 0]), lookup(l[:, 1])
    gi = np.flatnonzero((g[:, 7] > 0) & (gb >= 0))
    li = np.flatnonzero((l[:, 10] == 1) & (fr >= 0) & (to >= 0))
    buses, units, lines, fr, to = b[bi], g[gi], l[li], fr[li], to[li]
    nb = len(buses)
    slack = np.flatnonzero(buses[:, 1] == 3)
    if len(slack) != 1:
        raise ValueError("expected one in-service reference bus")
    if not gi.size or not li.size:
        raise ValueError("AC-OPF requires in-service generators and branches")
    if np.any((buses[:, 12] <= 0) | (buses[:, 12] > buses[:, 11])):
        raise ValueError("invalid bus voltage bounds")
    if np.any((units[:, 8] < units[:, 9]) | (units[:, 3] < units[:, 4])):
        raise ValueError("inverted generator bounds")
    if units.shape[1] > 10 and np.any(units[:, 10:16] != 0.0):
        raise ValueError("sloping generator PQ capability curves are unsupported")
    dispatchable_load = (units[:, 9] < 0) & (units[:, 8] == 0)
    if formulation == "matpower" and np.any(units[dispatchable_load, 3:5] != 0.0):
        raise ValueError("constant power factor dispatchable loads are unsupported")
    if np.any((lines[:, 2] == 0.0) & (lines[:, 3] == 0.0)):
        raise ValueError("zero series impedance")
    if np.any(lines[:, 5] < 0.0) or np.any(lines[:, 8] < 0.0):
        raise ValueError("negative branch rating or tap ratio")
    curves = [_cost_curve(costs[i]) for i in gi]
    pg, qg, poly, owner = _generator_slots(units, curves, base)
    rate = lines[:, 5] / base
    tap = np.where(lines[:, 8] == 0.0, 1.0, lines[:, 8])
    shift = np.deg2rad(lines[:, 9])
    bounds = _angle_limits(lines[:, 11:13])
    # The angle interior-point rows need finite slack. A feasible solution
    # can be rewrapped by integer turns without changing AC flows. Difference
    # constraints on those integers have a simple shortest path of at most
    # nb edges, each spanning at most one bound plus a turn for rounding.
    span = nb * (np.abs(bounds[np.isfinite(bounds)]).max(initial=0.0) + 4 * np.pi)
    bounds = np.clip(bounds, -span, span)
    grid = Grid.from_pi(
        name=name,
        base_mva=base,
        slack=slack[0],
        shunt=(buses[:, 4] + 1j * buses[:, 5]) / base,
        vm=buses[:, [12, 11]],
        generator_bus=gb[gi][owner],
        pg=pg,
        qg=qg,
        costs=poly,
        fr=fr,
        to=to,
        impedance=lines[:, 2] + 1j * lines[:, 3],
        y_fr=0.5j * lines[:, 4],
        y_to=0.5j * lines[:, 4],
        tap=tap,
        shift=shift,
        rate=rate,
    )
    demand = np.r_[buses[:, 2], buses[:, 3]] / base
    if not np.isfinite(demand).all() or not np.isfinite(bounds).all():
        raise ValueError("nonfinite normalized MATPOWER data")
    return MatpowerCase(grid, bounds, demand, b, g, l, costs, bi, gi, li, owner, labels, formulation)
