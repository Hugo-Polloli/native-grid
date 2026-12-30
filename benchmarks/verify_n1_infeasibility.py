"""Check the eight hard outage failures directly from the MATPOWER files.

The second-order cone and chordal semidefinite relaxations contain all hard
AC-feasible points. A dual vector z in the dual cone must satisfy
0 <= s^T z <= b^T z + |x|^T |A^T z| for any feasible Ax + s = b. The
voltage and generator boxes supply bounds on |x|. A strictly negative upper
bound therefore rules out a feasible dispatch, even with imperfect dual
stationarity. The calculations use double precision.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import clarabel
import numpy as np
from scipy.sparse import csc_matrix, hstack

# Zero-based indices into the in-service branch table of each MATPOWER file.
TARGET_OUTAGES: tuple[tuple[str, str, int, int, int, str], ...] = (
    ("14_ieee", "pglib_opf_case14_ieee.m", 0, 1, 2, "jabr_socp"),
    ("118_ieee", "pglib_opf_case118_ieee.m", 7, 8, 5, "chordal_sdp_phase1"),
    ("118_ieee", "pglib_opf_case118_ieee.m", 50, 38, 37, "chordal_sdp_phase1"),
    ("300_ieee", "pglib_opf_case300_ieee.m", 62, 20, 27, "jabr_socp"),
    ("300_ieee", "pglib_opf_case300_ieee.m", 65, 23, 25, "jabr_socp"),
    ("300_ieee", "pglib_opf_case300_ieee.m", 67, 25, 26, "jabr_socp"),
    ("300_ieee", "pglib_opf_case300_ieee.m", 89, 41, 42, "jabr_socp"),
    ("1888_rte", "pglib_opf_case1888_rte.m", 77, 228, 37, "jabr_socp"),
)

_HEADER_RE = re.compile(
    r"\s*function\s+mpc\s*=\s*(\w+)(?:[ \t]*\([ \t]*\))?[ \t]*;?(?=\n|\Z)"
)
_ASSIGN_RE = re.compile(r"\s*mpc\.(\w+)\s*=\s*")
_NUMBER_RE = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?\Z", re.ASCII
)
_STRING_PAT = r"'(?:[^'\n]|'')*'"
_COMMENT_RE = re.compile(_STRING_PAT + r"|%[^\n]*|\.\.\.[^\n]*\n")
_MATRIX_FIELDS = frozenset(("bus", "gen", "branch", "gencost", "areas"))
_LABEL_FIELDS = frozenset(("bus_name", "gentype", "genfuel"))

_UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2.0


@dataclass
class Network:
    name: str
    nb: int
    ng: int
    ne: int
    base_mva: float
    bus_ext: np.ndarray
    gen_bus_idx: np.ndarray
    f_idx: np.ndarray
    t_idx: np.ndarray
    gs_pu: np.ndarray
    bs_pu: np.ndarray
    vm_min: np.ndarray
    vm_max: np.ndarray
    pg_min: np.ndarray
    pg_max: np.ndarray
    qg_min: np.ndarray
    qg_max: np.ndarray
    rate_a: np.ndarray
    has_rate_mask: np.ndarray
    Gff: np.ndarray
    Bff: np.ndarray
    Gft: np.ndarray
    Bft: np.ndarray
    Gtf: np.ndarray
    Btf: np.ndarray
    Gtt: np.ndarray
    Btt: np.ndarray
    angle_bounds: np.ndarray
    demand: np.ndarray


def _parse_number(token: str) -> float:
    if _NUMBER_RE.fullmatch(token) is None:
        raise ValueError(f"Expected real MATPOWER literal, got {token[:48]!r}")
    val = float(token.replace("D", "E").replace("d", "e"))
    if not math.isfinite(val):
        raise ValueError("Nonfinite MATPOWER literal")
    return val


def _parse_matrix(body: str, field: str) -> np.ndarray:
    rows: list[list[float]] = []
    for raw_row in re.split(r"[;\n]", body):
        if not raw_row.strip():
            continue
        if re.search(r"^\s*,|,\s*,", raw_row):
            raise ValueError(f"Missing element in mpc.{field}")
        vals = [_parse_number(tok) for tok in raw_row.replace(",", " ").split()]
        if rows and len(vals) != len(rows[0]):
            raise ValueError(f"Ragged mpc.{field} table")
        rows.append(vals)
    return np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 0), dtype=np.float64)


def _parse_literal_case(data: bytes) -> dict[str, Any]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    def _strip(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("'"):
            return tok
        return " " if tok.startswith("...") else ""

    text = _COMMENT_RE.sub(_strip, text)
    header = _HEADER_RE.match(text)
    if header is None:
        raise ValueError("Expected MATPOWER function returning mpc")
    pos = header.end()
    tables: dict[str, Any] = {}
    while True:
        match = _ASSIGN_RE.match(text, pos)
        if match is None:
            if text[pos:].strip() in ("", "end", "end;"):
                break
            raise ValueError(f"Unexpected token near {text[pos : pos + 48]!r}")
        key = match.group(1)
        if key in tables:
            raise ValueError(f"Duplicate mpc.{key} assignment")
        pos = match.end()
        if key in _MATRIX_FIELDS:
            end = text.find("]", pos)
            if text[pos : pos + 1] != "[" or end < 0:
                raise ValueError(f"Expected numeric matrix for mpc.{key}")
            tables[key] = _parse_matrix(text[pos + 1 : end], key)
            pos = end + 1
        elif key in _LABEL_FIELDS:
            lbl = re.compile(r"\{((?:" + _STRING_PAT + r"|[\s;,])*)\}").match(text, pos)
            if lbl is None:
                raise ValueError(f"Expected string cell array for mpc.{key}")
            tables[key] = tuple(
                s[1:-1].replace("''", "'") for s in re.findall(_STRING_PAT, lbl.group(1))
            )
            pos = lbl.end()
        elif key in ("version", "baseMVA"):
            scalar = re.compile(r"([^;\n]+)").match(text, pos)
            if scalar is None:
                raise ValueError(f"Missing scalar mpc.{key}")
            raw = scalar.group(1).strip()
            if key == "version":
                if raw not in ("'2'", '"2"', "2"):
                    raise ValueError(f"Only MATPOWER version 2 is supported, got {raw!r}")
                tables[key] = "2"
            else:
                tables[key] = _parse_number(raw)
            pos = scalar.end()
        else:
            raise ValueError(f"Unsupported MATPOWER field mpc.{key}")
        term = re.compile(r"[ \t]*(?:;|\n|\Z)").match(text, pos)
        if term is None:
            raise ValueError(f"Unexpected trailing syntax after mpc.{key}")
        pos = term.end()

    required = {"version", "baseMVA", "bus", "gen", "branch", "gencost"}
    missing = required - tables.keys()
    if missing:
        raise ValueError(f"Missing MATPOWER fields: {sorted(missing)}")
    return tables


def _as_int_column(values: np.ndarray, field: str, *, positive: bool = False) -> np.ndarray:
    if (
        np.any(values != np.floor(values))
        or np.any(np.abs(values) > 2**53 - 1)
        or (positive and np.any(values <= 0))
    ):
        raise ValueError(f"Invalid integer entry in {field}")
    return values.astype(np.int64)


def _angle_limits(degrees: np.ndarray) -> np.ndarray:
    if np.any(degrees[:, 0] > degrees[:, 1]):
        raise ValueError("Inverted branch angle bounds")
    limits = np.deg2rad(degrees)
    off = (degrees == 0.0).all(axis=1) | (
        (degrees[:, 0] <= -360.0) & (degrees[:, 1] >= 360.0)
    )
    limits[off | (degrees[:, 0] < -360.0), 0] = -np.inf
    limits[off | (degrees[:, 1] > 360.0), 1] = np.inf
    return limits


def _is_connected(nb: int, fr: np.ndarray, to: np.ndarray) -> bool:
    if nb == 0:
        return False
    parent = list(range(nb))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v in zip(fr.tolist(), to.tolist()):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    root = find(0)
    return all(find(i) == root for i in range(1, nb))


def load_matpower_pglib(path: Path) -> Network:
    tables = _parse_literal_case(path.read_bytes())
    base = float(tables["baseMVA"])
    if base <= 0.0:
        raise ValueError("baseMVA must be positive")
    for field, cols in (("bus", 13), ("gen", 10), ("branch", 13), ("gencost", 5)):
        if tables[field].shape[1] < cols:
            raise ValueError(f"mpc.{field} requires at least {cols} columns")

    bus_t = tables["bus"]
    gen_t = tables["gen"]
    br_t = tables["branch"]
    cost_t = tables["gencost"]
    if len(cost_t) != len(gen_t):
        raise ValueError("Expected one active-power gencost row per generator")

    bus_ids = _as_int_column(bus_t[:, 0], "bus number", positive=True)
    if np.unique(bus_ids).size != len(bus_ids):
        raise ValueError("Duplicate bus number")
    if not np.isin(bus_t[:, 1], [1.0, 2.0, 3.0, 4.0]).all():
        raise ValueError("Invalid bus type")
    if not np.isin(br_t[:, 10], [0.0, 1.0]).all():
        raise ValueError("Invalid branch status")

    active_bus = np.flatnonzero(bus_t[:, 1] != 4.0)
    bus_map = {int(num): -1 for num in bus_ids}
    for new_i, old_i in enumerate(active_bus):
        bus_map[int(bus_ids[old_i])] = new_i

    def lookup(col: np.ndarray, label: str) -> np.ndarray:
        keys = _as_int_column(col, label, positive=True)
        out = np.empty(len(keys), dtype=np.int64)
        for i, key in enumerate(keys.tolist()):
            if key not in bus_map:
                raise ValueError(f"Unknown bus number {key} in {label}")
            out[i] = bus_map[key]
        return out

    gb = lookup(gen_t[:, 0], "gen bus")
    fr_all = lookup(br_t[:, 0], "branch from")
    to_all = lookup(br_t[:, 1], "branch to")

    active_gen = np.flatnonzero((gen_t[:, 7] > 0.0) & (gb >= 0))
    active_br = np.flatnonzero((br_t[:, 10] == 1.0) & (fr_all >= 0) & (to_all >= 0))

    buses = bus_t[active_bus]
    units = gen_t[active_gen]
    lines = br_t[active_br]
    fr = fr_all[active_br]
    to = to_all[active_br]
    nb = len(buses)
    ng = len(units)
    ne = len(lines)

    if len(np.flatnonzero(buses[:, 1] == 3.0)) != 1:
        raise ValueError("Expected exactly one in-service reference bus")
    if ng == 0 or ne == 0:
        raise ValueError("Network requires in-service generators and branches")
    if np.any(fr == to) or not _is_connected(nb, fr, to):
        raise ValueError("Self-loop or disconnected network")
    if np.any((buses[:, 12] <= 0.0) | (buses[:, 12] > buses[:, 11])):
        raise ValueError("Invalid bus voltage limits")
    if np.any((units[:, 8] < units[:, 9]) | (units[:, 3] < units[:, 4])):
        raise ValueError("Inverted generator limits")
    if units.shape[1] > 10 and np.any(units[:, 10:16] != 0.0):
        raise ValueError("Sloping generator PQ capability curves are unsupported")
    if np.any((lines[:, 2] == 0.0) & (lines[:, 3] == 0.0)):
        raise ValueError("Zero branch series impedance")
    if np.any(lines[:, 5] < 0.0) or np.any(lines[:, 8] < 0.0):
        raise ValueError("Negative branch thermal rating or tap ratio")

    tap = np.where(lines[:, 8] == 0.0, 1.0, lines[:, 8])
    shift = np.deg2rad(lines[:, 9])
    y_ser = 1.0 / (lines[:, 2] + 1j * lines[:, 3])
    y_ch = 0.5j * lines[:, 4]
    tr = tap * np.exp(1j * shift)
    Yff = (y_ser + y_ch) / (tap ** 2)
    Yft = -y_ser / np.conj(tr)
    Ytf = -y_ser / tr
    Ytt = y_ser + y_ch

    rate = lines[:, 5] / base
    if np.any((rate > 0.0) & (rate ** 2 == 0.0)):
        raise ValueError("Thermal rating underflow")

    angle_bounds = _angle_limits(lines[:, 11:13])
    demand = np.concatenate((buses[:, 2], buses[:, 3])) / base

    arrays = (
        Yff.real, Yff.imag, Yft.real, Yft.imag,
        Ytf.real, Ytf.imag, Ytt.real, Ytt.imag,
        demand, rate, buses[:, 4], buses[:, 5],
    )
    if not all(np.isfinite(arr).all() for arr in arrays):
        raise ValueError("Nonfinite normalized network data")

    return Network(
        name=path.stem,
        nb=nb,
        ng=ng,
        ne=ne,
        base_mva=base,
        bus_ext=bus_ids[active_bus].copy(),
        gen_bus_idx=gb[active_gen].copy(),
        f_idx=fr.copy(),
        t_idx=to.copy(),
        gs_pu=(buses[:, 4] / base).copy(),
        bs_pu=(buses[:, 5] / base).copy(),
        vm_min=buses[:, 12].copy(),
        vm_max=buses[:, 11].copy(),
        pg_min=(units[:, 9] / base).copy(),
        pg_max=(units[:, 8] / base).copy(),
        qg_min=(units[:, 4] / base).copy(),
        qg_max=(units[:, 3] / base).copy(),
        rate_a=rate.copy(),
        has_rate_mask=rate > 0.0,
        Gff=Yff.real.copy(),
        Bff=Yff.imag.copy(),
        Gft=Yft.real.copy(),
        Bft=Yft.imag.copy(),
        Gtf=Ytf.real.copy(),
        Btf=Ytf.imag.copy(),
        Gtt=Ytt.real.copy(),
        Btt=Ytt.imag.copy(),
        angle_bounds=angle_bounds,
        demand=demand,
    )


def remove_branch(net: Network, cut: int) -> Network:
    if not (0 <= cut < net.ne):
        raise ValueError(f"Cut index {cut} out of range for {net.ne} branches")
    keep = np.ones(net.ne, dtype=bool)
    keep[cut] = False
    f_c = net.f_idx[keep].copy()
    t_c = net.t_idx[keep].copy()
    if not _is_connected(net.nb, f_c, t_c):
        raise ValueError(f"Outage {net.name} cut {cut} disconnects the network")
    return Network(
        name=f"{net.name}_cut{cut}",
        nb=net.nb,
        ng=net.ng,
        ne=net.ne - 1,
        base_mva=net.base_mva,
        bus_ext=net.bus_ext.copy(),
        gen_bus_idx=net.gen_bus_idx.copy(),
        f_idx=f_c,
        t_idx=t_c,
        gs_pu=net.gs_pu.copy(),
        bs_pu=net.bs_pu.copy(),
        vm_min=net.vm_min.copy(),
        vm_max=net.vm_max.copy(),
        pg_min=net.pg_min.copy(),
        pg_max=net.pg_max.copy(),
        qg_min=net.qg_min.copy(),
        qg_max=net.qg_max.copy(),
        rate_a=net.rate_a[keep].copy(),
        has_rate_mask=net.has_rate_mask[keep].copy(),
        Gff=net.Gff[keep].copy(),
        Bff=net.Bff[keep].copy(),
        Gft=net.Gft[keep].copy(),
        Bft=net.Bft[keep].copy(),
        Gtf=net.Gtf[keep].copy(),
        Btf=net.Btf[keep].copy(),
        Gtt=net.Gtt[keep].copy(),
        Btt=net.Btt[keep].copy(),
        angle_bounds=net.angle_bounds[keep].copy(),
        demand=net.demand.copy(),
    )


def _chordal_cliques_min_degree(nb: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    adj: list[set[int]] = [set() for _ in range(nb)]
    for u, v in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    remaining = set(range(nb))
    raw_cliques: list[frozenset[int]] = []
    while remaining:
        u = min(remaining, key=lambda x: (len(adj[x]), x))
        nbrs = list(adj[u])
        raw_cliques.append(frozenset([u] + nbrs))
        for i in range(len(nbrs)):
            a = nbrs[i]
            adj[a].discard(u)
            for j in range(i + 1, len(nbrs)):
                b = nbrs[j]
                adj[a].add(b)
                adj[b].add(a)
        adj[u].clear()
        remaining.remove(u)

    raw_cliques.sort(key=len, reverse=True)
    maximal: list[frozenset[int]] = []
    for clq in raw_cliques:
        if not any(clq.issubset(m) for m in maximal):
            maximal.append(clq)
    return [sorted(c) for c in maximal]


def _svec_index(i: int, j: int) -> int:
    return (j * (j + 1)) // 2 + i


def _unpack_svec(vec: np.ndarray, dim: int) -> np.ndarray:
    mat = np.zeros((dim, dim), dtype=np.float64)
    inv_s2 = 1.0 / math.sqrt(2.0)
    idx = 0
    for j in range(dim):
        for i in range(j + 1):
            val = float(vec[idx])
            if i == j:
                mat[i, i] = val
            else:
                scaled = val * inv_s2
                mat[i, j] = scaled
                mat[j, i] = scaled
            idx += 1
    return mat


def _pack_svec(mat: np.ndarray) -> np.ndarray:
    dim = mat.shape[0]
    s2 = math.sqrt(2.0)
    out = np.empty((dim * (dim + 1)) // 2, dtype=np.float64)
    idx = 0
    for j in range(dim):
        for i in range(j + 1):
            out[idx] = mat[i, j] if i == j else mat[i, j] * s2
            idx += 1
    return out


def _build_common_constraints(
    net: Network,
    pairs: list[tuple[int, int]],
    branch_pair: np.ndarray,
    branch_sign: np.ndarray,
) -> tuple[
    list[int],
    list[int],
    list[float],
    list[float],
    list[Any],
    list[tuple[str, int, int]],
    int,
    dict[str, int],
]:
    """Assemble power balance, box bounds, angle tangent cones, and thermal SOCs."""
    n, m, ng = net.nb, net.ne, net.ng
    npairs = len(pairs)
    off_w = 0
    off_pg = n
    off_qg = n + ng
    off_c = n + 2 * ng
    off_s = off_c + npairs
    n_vars = off_s + npairs

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_list: list[float] = []
    cones: list[Any] = []
    cone_meta: list[tuple[str, int, int]] = []

    def add(r: int, col: int, val: float) -> None:
        if val != 0.0:
            rows.append(r)
            cols.append(col)
            vals.append(float(val))

    row = 0

    # Real and reactive balances have zero cone slack.
    eq_start = row
    for i in range(n):
        add(row + i, off_w + i, -net.gs_pu[i])
        add(row + n + i, off_w + i, net.bs_pu[i])
    for gi in range(ng):
        bi = int(net.gen_bus_idx[gi])
        add(row + bi, off_pg + gi, 1.0)
        add(row + n + bi, off_qg + gi, 1.0)
    for e in range(m):
        f, t = int(net.f_idx[e]), int(net.t_idx[e])
        p = int(branch_pair[e])
        sgn = float(branch_sign[e])
        add(row + f, off_w + f, -net.Gff[e])
        add(row + f, off_c + p, -net.Gft[e])
        add(row + f, off_s + p, -net.Bft[e] * sgn)
        add(row + n + f, off_w + f, net.Bff[e])
        add(row + n + f, off_c + p, net.Bft[e])
        add(row + n + f, off_s + p, -net.Gft[e] * sgn)
        add(row + t, off_w + t, -net.Gtt[e])
        add(row + t, off_c + p, -net.Gtf[e])
        add(row + t, off_s + p, net.Btf[e] * sgn)
        add(row + n + t, off_w + t, net.Btt[e])
        add(row + n + t, off_c + p, net.Btf[e])
        add(row + n + t, off_s + p, net.Gtf[e] * sgn)
    b_list.extend(float(v) for v in net.demand)
    row += 2 * n
    cones.append(clarabel.ZeroConeT(2 * n))
    cone_meta.append(("zero", eq_start, 2 * n))

    # Voltage, generation and angle bounds have nonnegative slack.
    nn_start = row
    for i in range(n):
        add(row, off_w + i, 1.0)
        b_list.append(float(net.vm_max[i] ** 2))
        row += 1
        add(row, off_w + i, -1.0)
        b_list.append(float(-(net.vm_min[i] ** 2)))
        row += 1
    for gi in range(ng):
        add(row, off_pg + gi, 1.0)
        b_list.append(float(net.pg_max[gi]))
        row += 1
        add(row, off_pg + gi, -1.0)
        b_list.append(float(-net.pg_min[gi]))
        row += 1
        add(row, off_qg + gi, 1.0)
        b_list.append(float(net.qg_max[gi]))
        row += 1
        add(row, off_qg + gi, -1.0)
        b_list.append(float(-net.qg_min[gi]))
        row += 1

    half_pi = 0.5 * math.pi - 1e-6
    for e in range(m):
        alo, ahi = float(net.angle_bounds[e, 0]), float(net.angle_bounds[e, 1])
        if alo > -half_pi and ahi < half_pi:
            p = int(branch_pair[e])
            sgn = float(branch_sign[e])
            add(row, off_c + p, -1.0)
            b_list.append(0.0)
            row += 1
            add(row, off_s + p, sgn)
            add(row, off_c + p, -math.tan(ahi))
            b_list.append(0.0)
            row += 1
            add(row, off_s + p, -sgn)
            add(row, off_c + p, math.tan(alo))
            b_list.append(0.0)
            row += 1

    nn_dim = row - nn_start
    cones.append(clarabel.NonnegativeConeT(nn_dim))
    cone_meta.append(("nonneg", nn_start, nn_dim))

    # Thermal apparent-power SOC(3) cones at both ends of each rated branch
    for e in range(m):
        if not net.has_rate_mask[e]:
            continue
        f, t = int(net.f_idx[e]), int(net.t_idx[e])
        p = int(branch_pair[e])
        sgn = float(branch_sign[e])
        ra = float(net.rate_a[e])

        soc_start = row
        b_list.append(ra)
        row += 1
        add(row, off_w + f, -net.Gff[e])
        add(row, off_c + p, -net.Gft[e])
        add(row, off_s + p, -net.Bft[e] * sgn)
        b_list.append(0.0)
        row += 1
        add(row, off_w + f, net.Bff[e])
        add(row, off_c + p, net.Bft[e])
        add(row, off_s + p, -net.Gft[e] * sgn)
        b_list.append(0.0)
        row += 1
        cones.append(clarabel.SecondOrderConeT(3))
        cone_meta.append(("soc", soc_start, 3))

        soc_start = row
        b_list.append(ra)
        row += 1
        add(row, off_w + t, -net.Gtt[e])
        add(row, off_c + p, -net.Gtf[e])
        add(row, off_s + p, net.Btf[e] * sgn)
        b_list.append(0.0)
        row += 1
        add(row, off_w + t, net.Btt[e])
        add(row, off_c + p, net.Btf[e])
        add(row, off_s + p, net.Gtf[e] * sgn)
        b_list.append(0.0)
        row += 1
        cones.append(clarabel.SecondOrderConeT(3))
        cone_meta.append(("soc", soc_start, 3))

    offsets = {
        "off_w": off_w,
        "off_pg": off_pg,
        "off_qg": off_qg,
        "off_c": off_c,
        "off_s": off_s,
        "n_vars": n_vars,
    }
    return rows, cols, vals, b_list, cones, cone_meta, row, offsets


def build_jabr_socp(net: Network) -> dict[str, Any]:
    pair_map: dict[tuple[int, int], int] = {}
    pairs: list[tuple[int, int]] = []
    branch_pair = np.empty(net.ne, dtype=np.int64)
    branch_sign = np.empty(net.ne, dtype=np.float64)
    for e in range(net.ne):
        f, t = int(net.f_idx[e]), int(net.t_idx[e])
        if f < t:
            key, sgn = (f, t), 1.0
        else:
            key, sgn = (t, f), -1.0
        idx = pair_map.get(key)
        if idx is None:
            idx = len(pairs)
            pair_map[key] = idx
            pairs.append(key)
        branch_pair[e] = idx
        branch_sign[e] = sgn

    rows, cols, vals, b_list, cones, cone_meta, row, off = _build_common_constraints(
        net, pairs, branch_pair, branch_sign
    )

    def add(r: int, col: int, val: float) -> None:
        if val != 0.0:
            rows.append(r)
            cols.append(col)
            vals.append(float(val))

    # Each edge obeys ||(2 c_p, 2 s_p, w_u - w_v)||_2 <= w_u + w_v.
    for p, (u, v) in enumerate(pairs):
        soc_start = row
        add(row, off["off_w"] + u, -1.0)
        add(row, off["off_w"] + v, -1.0)
        b_list.append(0.0)
        row += 1
        add(row, off["off_c"] + p, -2.0)
        b_list.append(0.0)
        row += 1
        add(row, off["off_s"] + p, -2.0)
        b_list.append(0.0)
        row += 1
        add(row, off["off_w"] + u, -1.0)
        add(row, off["off_w"] + v, 1.0)
        b_list.append(0.0)
        row += 1
        cones.append(clarabel.SecondOrderConeT(4))
        cone_meta.append(("soc", soc_start, 4))

    A = csc_matrix((vals, (rows, cols)), shape=(row, off["n_vars"]), dtype=np.float64)
    b = np.asarray(b_list, dtype=np.float64)
    P = csc_matrix((off["n_vars"], off["n_vars"]), dtype=np.float64)
    q = np.zeros(off["n_vars"], dtype=np.float64)
    return {
        "P": P,
        "q": q,
        "A": A,
        "b": b,
        "cones": cones,
        "cone_meta": cone_meta,
        "pairs": pairs,
        "n_rows": row,
        **off,
    }


def build_chordal_sdp(net: Network) -> dict[str, Any]:
    orig_edges = [(int(net.f_idx[e]), int(net.t_idx[e])) for e in range(net.ne)]
    cliques = _chordal_cliques_min_degree(net.nb, orig_edges)

    pair_map: dict[tuple[int, int], int] = {}
    pairs: list[tuple[int, int]] = []
    for clq in cliques:
        for i in range(len(clq)):
            for j in range(i + 1, len(clq)):
                key = (clq[i], clq[j])
                if key not in pair_map:
                    pair_map[key] = len(pairs)
                    pairs.append(key)

    branch_pair = np.empty(net.ne, dtype=np.int64)
    branch_sign = np.empty(net.ne, dtype=np.float64)
    for e in range(net.ne):
        f, t = int(net.f_idx[e]), int(net.t_idx[e])
        if f < t:
            branch_pair[e] = pair_map[(f, t)]
            branch_sign[e] = 1.0
        else:
            branch_pair[e] = pair_map[(t, f)]
            branch_sign[e] = -1.0

    rows, cols, vals, b_list, cones, cone_meta, row, off = _build_common_constraints(
        net, pairs, branch_pair, branch_sign
    )

    def add(r: int, col: int, val: float) -> None:
        if val != 0.0:
            rows.append(r)
            cols.append(col)
            vals.append(float(val))

    # Real symmetric lift M = [[C, -S], [S, C]] >= 0 for each maximal clique
    s2 = math.sqrt(2.0)
    for clq in cliques:
        d = len(clq)
        dim = 2 * d
        ntri = (dim * (dim + 1)) // 2
        psd_start = row
        for c_i in range(dim):
            for r_i in range(c_i + 1):
                scale = 1.0 if r_i == c_i else s2
                cur_row = psd_start + _svec_index(r_i, c_i)
                if r_i < d and c_i < d:
                    u, v = clq[r_i], clq[c_i]
                    if r_i == c_i:
                        add(cur_row, off["off_w"] + u, -scale)
                    else:
                        add(cur_row, off["off_c"] + pair_map[(u, v)], -scale)
                elif r_i >= d and c_i >= d:
                    u, v = clq[r_i - d], clq[c_i - d]
                    if r_i == c_i:
                        add(cur_row, off["off_w"] + u, -scale)
                    else:
                        add(cur_row, off["off_c"] + pair_map[(u, v)], -scale)
                else:
                    c_j = c_i - d
                    if r_i < c_j:
                        p = pair_map[(clq[r_i], clq[c_j])]
                        add(cur_row, off["off_s"] + p, scale)
                    elif r_i > c_j:
                        p = pair_map[(clq[c_j], clq[r_i])]
                        add(cur_row, off["off_s"] + p, -scale)
        b_list.extend([0.0] * ntri)
        row += ntri
        cones.append(clarabel.PSDTriangleConeT(dim))
        cone_meta.append(("psd", psd_start, dim))

    A = csc_matrix((vals, (rows, cols)), shape=(row, off["n_vars"]), dtype=np.float64)
    b = np.asarray(b_list, dtype=np.float64)
    P = csc_matrix((off["n_vars"], off["n_vars"]), dtype=np.float64)
    q = np.zeros(off["n_vars"], dtype=np.float64)
    return {
        "P": P,
        "q": q,
        "A": A,
        "b": b,
        "cones": cones,
        "cone_meta": cone_meta,
        "cliques": cliques,
        "pairs": pairs,
        "n_rows": row,
        **off,
    }


def _variable_box_upper(net: Network, model: dict[str, Any]) -> np.ndarray:
    """Upper bound U_k >= |x_k| for every variable x_k in the relaxation."""
    n, ng = net.nb, net.ng
    upper = np.zeros(model["n_vars"], dtype=np.float64)
    upper[model["off_w"] : model["off_w"] + n] = net.vm_max ** 2
    upper[model["off_pg"] : model["off_pg"] + ng] = np.maximum(
        np.abs(net.pg_min), np.abs(net.pg_max)
    )
    upper[model["off_qg"] : model["off_qg"] + ng] = np.maximum(
        np.abs(net.qg_min), np.abs(net.qg_max)
    )
    for p, (u, v) in enumerate(model["pairs"]):
        uv = float(net.vm_max[u] * net.vm_max[v])
        upper[model["off_c"] + p] = uv
        upper[model["off_s"] + p] = uv
    if not np.all(np.isfinite(upper)):
        raise ValueError("Nonfinite variable box upper bound")
    return upper * (1.0 + 1e-14)


def _gamma(count: int) -> float:
    nu = count * _UNIT_ROUNDOFF
    if nu >= 0.5:
        raise ValueError(f"Summation length {count} too large for float64 gamma bound")
    return nu / (1.0 - nu)


def _project_and_verify_dual(
    net: Network,
    model: dict[str, Any],
    z_raw: np.ndarray,
    *,
    phase1_thermal: bool,
) -> dict[str, Any]:
    """Project z strictly into K* and compute a rounding-aware bound on s^T z."""
    z = np.array(z_raw, dtype=np.float64, copy=True)
    b = model["b"]
    A = model["A"]
    if not np.all(np.isfinite(z)):
        raise ValueError("Nonfinite dual vector from Clarabel")

    bz_init = float(b @ z)
    if not math.isfinite(bz_init) or bz_init >= 0.0:
        raise ValueError(f"Expected strictly negative b^T z, got {bz_init}")
    if not phase1_thermal:
        z *= -1.0 / bz_init

    # Project z into the dual cone before bounding the residual.
    for ctype, start, dim in model["cone_meta"]:
        if ctype == "zero":
            continue
        if ctype == "nonneg":
            z[start : start + dim] = np.maximum(z[start : start + dim], 0.0)
        elif ctype == "soc":
            blk = z[start : start + dim]
            nrm = float(np.linalg.norm(blk[1:]))
            target = nrm * (1.0 + 1e-13) + 1e-15
            if blk[0] < target:
                blk[0] = target
        elif ctype == "psd":
            ntri = (dim * (dim + 1)) // 2
            mat = _unpack_svec(z[start : start + ntri], dim)
            mat = 0.5 * (mat + mat.T)
            evals, evecs = np.linalg.eigh(mat)
            max_abs = float(np.max(np.abs(evals)))
            # Keep a small positive eigenvalue floor to absorb pack/unpack rounding
            eig_floor = 1e-13 * max(1.0, max_abs)
            if float(evals[0]) < eig_floor:
                evals = np.maximum(evals, eig_floor)
                mat = (evecs * evals) @ evecs.T
                mat = 0.5 * (mat + mat.T)
                z[start : start + ntri] = _pack_svec(mat)

    # Independently check cone membership of the projected vector z
    nn_viol = 0.0
    soc_viol = 0.0
    psd_viol = 0.0
    min_psd_margin = math.inf
    for ctype, start, dim in model["cone_meta"]:
        if ctype == "nonneg":
            nn_viol = max(nn_viol, float(np.max(-z[start : start + dim], initial=0.0)))
        elif ctype == "soc":
            blk = z[start : start + dim]
            soc_viol = max(soc_viol, float(np.linalg.norm(blk[1:]) - blk[0]))
        elif ctype == "psd":
            ntri = (dim * (dim + 1)) // 2
            mat = _unpack_svec(z[start : start + ntri], dim)
            frob = float(np.linalg.norm(mat, ord="fro"))
            eig_min = float(np.linalg.eigvalsh(mat)[0])
            # Conservative eigenvalue perturbation margin for symmetric float64 rounding
            eig_margin = eig_min - (16.0 * dim * _UNIT_ROUNDOFF * max(1.0, frob))
            min_psd_margin = min(min_psd_margin, eig_margin)
            psd_viol = max(psd_viol, max(0.0, -eig_min))

    if min_psd_margin == math.inf:
        min_psd_margin = 0.0

    # Rounding-aware evaluation of b^T z and A^T z
    bz = float(b @ z)
    bz_abs_sum = float(np.abs(b) @ np.abs(z))
    bz_round_err = _gamma(2 * len(b)) * bz_abs_sum

    AT = A.T.tocsr()
    atz = AT @ z
    atz_abs = np.abs(AT) @ np.abs(z)
    row_nnz = np.diff(AT.indptr)
    atz_round_err = np.array(
        [_gamma(2 * int(k)) * float(v) for k, v in zip(row_nnz, atz_abs)],
        dtype=np.float64,
    )

    upper = _variable_box_upper(net, model)
    primal_err_terms = np.abs(atz) + atz_round_err
    dot_err = float(np.dot(upper, primal_err_terms)) * (1.0 + _gamma(2 * len(upper) + 2))
    safe_upper_bound = math.nextafter(math.fsum((bz, bz_round_err, dot_err)), math.inf)

    psd_ok = (min_psd_margin >= 0.0) if any(c[0] == "psd" for c in model["cone_meta"]) else True
    valid = (
        (safe_upper_bound < 0.0)
        and (nn_viol == 0.0)
        and (soc_viol <= 0.0)
        and (psd_viol == 0.0)
        and psd_ok
    )

    out: dict[str, Any] = {
        "valid": bool(valid),
        "b_dot_z": bz,
        "atz_inf": float(np.max(np.abs(atz))),
        "rounding_margin": float(bz_round_err + dot_err),
        "safe_upper_bound": float(safe_upper_bound),
        "max_nonneg_viol": float(nn_viol),
        "max_soc_viol": float(soc_viol),
        "max_psd_viol": float(psd_viol),
        "min_psd_eig_margin": float(min_psd_margin),
    }

    if phase1_thermal:
        t_rows = [
            start
            for ctype, start, dim in model["cone_meta"]
            if ctype == "soc" and dim == 3
        ]
        eth_z = float(np.sum(z[t_rows]))
        eth_round = _gamma(len(t_rows)) * float(np.sum(np.abs(z[t_rows])))
        eth_min = eth_z - eth_round
        if eth_min <= 0.0:
            raise ValueError(f"Nonpositive thermal dual sum {eth_min}")
        out["eth_dot_z"] = eth_z
        out["min_thermal_overload_pu"] = float((-safe_upper_bound) / (eth_z + eth_round))
        if safe_upper_bound >= 0.0:
            out["valid"] = False

    return out


def verify_outage(
    net_full: Network,
    stem: str,
    cut: int,
    expected_from_ext: int,
    expected_to_ext: int,
    method: str,
) -> dict[str, Any]:
    from_ext = int(net_full.bus_ext[int(net_full.f_idx[cut])])
    to_ext = int(net_full.bus_ext[int(net_full.t_idx[cut])])
    if (from_ext, to_ext) != (expected_from_ext, expected_to_ext):
        raise ValueError(
            f"{stem} cut {cut} endpoint mismatch: got ({from_ext}, {to_ext}), "
            f"expected ({expected_from_ext}, {expected_to_ext})"
        )

    net_cut = remove_branch(net_full, cut)
    t0 = time.perf_counter()

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 500
    settings.tol_gap_abs = 1e-10
    settings.tol_gap_rel = 1e-10
    settings.tol_feas = 1e-10

    if method == "jabr_socp":
        model = build_jabr_socp(net_cut)
        settings.tol_infeas_abs = 1e-10
        settings.tol_infeas_rel = 1e-10
        sol = clarabel.DefaultSolver(
            model["P"], model["q"], model["A"], model["b"], model["cones"], settings
        ).solve()
        status = str(sol.status)
        if "PrimalInfeasible" not in status:
            raise RuntimeError(f"{stem} cut {cut}: unexpected Jabr SOCP status {status}")
        proof = _project_and_verify_dual(
            net_cut, model, np.asarray(sol.z, dtype=np.float64), phase1_thermal=False
        )
    elif method == "chordal_sdp_phase1":
        model = build_chordal_sdp(net_cut)
        t_rows = [
            start
            for ctype, start, dim in model["cone_meta"]
            if ctype == "soc" and dim == 3
        ]
        col_t = csc_matrix(
            ([-1.0] * len(t_rows), (t_rows, [0] * len(t_rows))),
            shape=(model["n_rows"], 1),
            dtype=np.float64,
        )
        A_ext = hstack([model["A"], col_t], format="csc")
        P_ext = csc_matrix((model["n_vars"] + 1, model["n_vars"] + 1), dtype=np.float64)
        q_ext = np.zeros(model["n_vars"] + 1, dtype=np.float64)
        q_ext[model["n_vars"]] = 1.0
        sol = clarabel.DefaultSolver(
            P_ext, q_ext, A_ext, model["b"], model["cones"], settings
        ).solve()
        status = str(sol.status)
        proof = _project_and_verify_dual(
            net_cut, model, np.asarray(sol.z, dtype=np.float64), phase1_thermal=True
        )
    else:
        raise ValueError(f"Unknown method {method}")

    elapsed = time.perf_counter() - t0
    return {
        "stem": stem,
        "cut": cut,
        "from_ext": from_ext,
        "to_ext": to_ext,
        "method": method,
        "clarabel_status": status,
        "n_vars": int(model["n_vars"]),
        "n_rows": int(model["n_rows"]),
        "solve_and_check_s": round(elapsed, 4),
        **proof,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify global infeasibility bounds for eight N-1 AC-OPF outages."
    )
    parser.add_argument(
        "--cases-dir",
        type=Path,
        required=True,
        help="Directory containing the four pglib MATPOWER .m files.",
    )
    parser.add_argument(
        "--outage",
        action="append",
        default=None,
        help="Optional filter in stem:cut form (repeatable). Defaults to all eight.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to write structured JSON results.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    cases_dir = args.cases_dir.expanduser().resolve()
    if not cases_dir.is_dir():
        print(f"Error: cases directory not found: {cases_dir}", file=sys.stderr)
        return 2

    selected: list[tuple[str, str, int, int, int, str]]
    if args.outage is None:
        selected = list(TARGET_OUTAGES)
    else:
        want = set(args.outage)
        selected = [t for t in TARGET_OUTAGES if f"{t[0]}:{t[2]}" in want]
        found = {f"{t[0]}:{t[2]}" for t in selected}
        unknown = sorted(want - found)
        if unknown:
            print(f"Error: unknown outage filter(s): {', '.join(unknown)}", file=sys.stderr)
            return 2

    loaded: dict[str, Network] = {}
    results: list[dict[str, Any]] = []
    all_ok = True

    print(
        f"{'case':<10} {'cut':>3} {'method':<19} {'ok':<5} "
        f"{'b^Tz':>10} {'margin':>9} {'upper_bnd':>11} {'atz_inf':>9} "
        f"{'cone_v':>8} {'min_ovl_pu':>10}"
    )
    for stem, filename, cut, f_ext, t_ext, method in selected:
        if stem not in loaded:
            case_path = cases_dir / filename
            if not case_path.is_file():
                print(f"Error: missing MATPOWER file: {case_path}", file=sys.stderr)
                return 2
            loaded[stem] = load_matpower_pglib(case_path)

        rec = verify_outage(loaded[stem], stem, cut, f_ext, t_ext, method)
        results.append(rec)
        all_ok = all_ok and rec["valid"]
        cone_v = max(rec["max_nonneg_viol"], rec["max_soc_viol"], rec["max_psd_viol"])
        ovl = (
            f"{rec['min_thermal_overload_pu']:.6f}"
            if "min_thermal_overload_pu" in rec
            else "-"
        )
        print(
            f"{stem:<10} {cut:>3} {method:<19} {str(rec['valid']):<5} "
            f"{rec['b_dot_z']:>10.6f} {rec['rounding_margin']:>9.2e} "
            f"{rec['safe_upper_bound']:>11.6f} {rec['atz_inf']:>9.2e} "
            f"{cone_v:>8.1e} {ovl:>10}"
        )

    max_nn = max(r["max_nonneg_viol"] for r in results)
    max_soc = max(r["max_soc_viol"] for r in results)
    max_psd = max(r["max_psd_viol"] for r in results)
    max_atz = max(r["atz_inf"] for r in results)
    worst_upper = max(r["safe_upper_bound"] for r in results)

    print(
        f"\n{sum(r['valid'] for r in results)}/{len(results)} verified | "
        f"worst upper_bound={worst_upper:.6f} | max atz_inf={max_atz:.2e} | "
        f"max cone viol (nn={max_nn:.1e}, soc={max_soc:.1e}, psd={max_psd:.1e})"
    )

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "all_verified": all_ok,
            "max_nonneg_viol": max_nn,
            "max_soc_viol": max_soc,
            "max_psd_viol": max_psd,
            "max_atz_inf": max_atz,
            "worst_safe_upper_bound": worst_upper,
            "results": results,
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
