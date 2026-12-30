# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Static AC studies of explicit PSS/E revision 33 records.

Use the RAW header or the explicit GO C1/C2 rating convention. Keep the topology,
unit states, tap settings and initial switched-shunt susceptances fixed.
This deliberately narrow reader rejects unsupported electrical equipment.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np

from .api import Grid
from .iidm import IidmCase, _Branches
from .iidm_devices import IidmStudy


_SECTIONS = (
    "BUS",
    "LOAD",
    "FIXED SHUNT",
    "GENERATOR",
    "BRANCH",
    "TRANSFORMER",
    "AREA",
    "TWO-TERMINAL DC",
    "VSC DC LINE",
    "IMPEDANCE CORRECTION",
    "MULTI-TERMINAL DC",
    "MULTI-SECTION LINE",
    "ZONE",
    "INTER-AREA TRANSFER",
    "OWNER",
    "FACTS DEVICE",
    "SWITCHED SHUNT",
    "GNE",
    "INDUCTION MACHINE",
)


def _records(raw):
    lines = raw.decode("utf-8-sig").splitlines()
    if len(lines) < 4:
        raise ValueError("truncated RAW 33 input")
    header = _fields((1, lines[0].partition("/")[0]), 6)
    if header[0] != 0 or header[2] != 33 or header[1] <= 0 or header[5] <= 0:
        raise ValueError("expected a complete revision 33 RAW case with positive MVA base and frequency")
    if not all(x.is_integer() for x in header[3:5]):
        raise ValueError("invalid RAW branch rating mode")
    tables = {name: [] for name in _SECTIONS}
    section = 0
    done = False
    for number, line in enumerate(lines[3:], 4):
        line = line.strip()
        if not line:
            continue
        if done:
            raise ValueError(f"line {number}: trailing records after Q")
        if section == len(_SECTIONS):
            if line.upper() != "Q":
                raise ValueError(f"line {number}: expected final Q")
            done = True
            continue
        if re.match(r"^0\s*/", line):
            marker = " ".join(line.partition("/")[2].upper().replace(",", " ").split())
            expected = "END OF " + _SECTIONS[section] + " DATA"
            section += 1
            if section < len(_SECTIONS):
                expected += " BEGIN " + _SECTIONS[section] + " DATA"
            if marker != expected:
                raise ValueError(f"line {number}: expected {expected}")
        else:
            tables[_SECTIONS[section]].append((number, line))
    if not done:
        raise ValueError("incomplete RAW 33 sections or missing final Q")
    supported = {
        "BUS",
        "LOAD",
        "FIXED SHUNT",
        "GENERATOR",
        "BRANCH",
        "TRANSFORMER",
        "IMPEDANCE CORRECTION",
        "SWITCHED SHUNT",
        "AREA",
        "ZONE",
        "OWNER",
    }
    for kind, entries in tables.items():
        if entries and kind not in supported:
            raise ValueError(f"unsupported RAW {kind} records")
    return header, tables


def _fields(record, lengths, text=()):
    line, raw = record
    try:
        cols = next(csv.reader([raw], quotechar="'", skipinitialspace=True, strict=True))
        if len(cols) not in ((lengths,) if isinstance(lengths, int) else lengths):
            raise ValueError("unexpected field count")
        for i, value in enumerate(cols):
            if i in text:
                cols[i] = value.strip()
            else:
                x = float(value)
                if not math.isfinite(x):
                    raise ValueError("nonfinite numeric field")
                cols[i] = x
        return cols
    except (csv.Error, ValueError) as exc:
        raise ValueError(f"invalid RAW fields on line {line}: {exc}") from exc


def _id(x):
    if not 0 < x <= 999997 or not x.is_integer():
        raise ValueError(f"invalid RAW identifier {x}")
    return int(x)


def _status(x):
    if x not in (0, 1):
        raise ValueError("expected a binary RAW equipment status")
    return bool(x)


def _curves(tables):
    curves = {}
    for record in tables["IMPEDANCE CORRECTION"]:
        r = _fields(record, range(5, 24, 2))
        key = _id(r[0])
        x, y = r[1::2], r[2::2]
        while x and x[-1] == y[-1] == 0:
            x.pop()
            y.pop()
        if key in curves or len(x) < 2 or min(y) <= 0 or any(a >= b for a, b in zip(x, x[1:])):
            raise ValueError("invalid RAW impedance correction table")
        curves[key] = (x, y)
    return curves


def _transformers(tables, buses, base, go_ratings):
    rows = tables["TRANSFORMER"]
    if len(rows) % 4:
        raise ValueError("expected four records per two-winding transformer")
    curves = _curves(tables)
    for k in range(0, len(rows), 4):
        h = _fields(rows[k], 21, (3, 10, 20))
        z = _fields(rows[k + 1], 3)
        w = _fields(rows[k + 2], 17)
        t = _fields(rows[k + 3], 2)
        if h[2] != 0 or h[4] != 1 or h[5] not in (1, 2) or h[6] != 1 or t[0] != 1 or w[0] <= 0:
            raise ValueError("expected two windings with CW=CM=1, CZ=1 or 2 and unit WINDV2")
        impedance = complex(z[0], z[1])
        nomv_mismatch = False
        for bus, nominal in zip(h[:2], (w[1], t[1])):
            if bus not in buses:
                raise ValueError("unknown bus of RAW T")
            if nominal < 0:
                raise ValueError("negative RAW winding nominal voltage")
            if nominal not in (0, buses[bus][2]):
                if h[5] == 2:
                    raise ValueError("CZ=2 requires matching winding and bus voltage bases")
                if not go_ratings:
                    raise ValueError(
                        "CZ=1 requires matching winding and bus voltage bases unless go_ratings=True"
                    )
                nomv_mismatch = True
        if h[5] == 2:
            if z[2] <= 0:
                raise ValueError("nonpositive RAW winding MVA base")
            impedance *= base / z[2]
        code = abs(w[6])
        if code not in (0, 1, 3):
            raise ValueError("unsupported RAW transformer control")
        tap = w[0] * np.exp(1j * np.deg2rad(w[2]))
        factor = 1.0
        if w[13] != 0:
            data = curves.get(_id(w[13]))
            if code == 0 or data is None:
                raise ValueError("unsupported or missing RAW impedance correction")
            x, y = data
            u = w[0] if code == 1 else w[2]
            if not x[0] <= u <= x[-1]:
                raise ValueError("transformer outside impedance correction domain")
            factor = float(np.interp(u, x, y))
        # MAG1 and MAG2 lie outside the ideal tap. Grid.from_pi and
        # _Branches both expect the from-side shunt inside the tap.
        y1 = complex(h[7], h[8]) * w[0] ** 2
        yield h[0], h[1], h[3], h[11], impedance * factor, y1, 0j, tap, w[3], factor, nomv_mismatch


def _lines(rows):
    for line in rows:
        r = _fields(line, 24, (2,))
        z = complex(r[3], r[4])
        yf = complex(r[9], r[10] + r[5] / 2)
        yt = complex(r[11], r[12] + r[5] / 2)
        yield r[0], r[1], r[2], r[13], z, yf, yt, 1.0, r[6], 1.0, False


def read_raw33(source: str | Path | bytes, *, go_ratings: bool = False) -> IidmStudy:
    """Read an explicit revision 33 AC snapshot.

    The header selects MVA or nominal-voltage current at each equipment type.
    With go_ratings=True, lines always use current and transformers use
    apparent power as in GO C1/C2. Zero means no permanent rating. Generator
    P and Q boxes are fixed, and the objective minimizes squared MW deviation
    from PG. A topology with multiple active components is rejected.
    """
    if type(go_ratings) is not bool:
        raise TypeError("go_ratings must be a boolean")
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _import(raw, go_ratings)
    except ArithmeticError as exc:
        raise ValueError("unrepresentable RAW electrical data") from exc


def _import(raw, go_ratings):
    header, tables = _records(raw)
    base = header[1]
    xf_current, line_current = (False, True) if go_ratings else (header[3] > 0, header[4] > 0)
    buses = {}
    for record in tables["BUS"]:
        row = _fields(record, 13, (1,))
        key = _id(row[0])
        if key in buses or row[3] not in (1, 2, 3, 4):
            raise ValueError("duplicate or invalid RAW bus")
        if row[3] != 4 and (row[2] <= 0 or not 0 < row[10] <= row[9] or row[7] < 0):
            raise ValueError("invalid bus base voltage, initial voltage or NVLO/NVHI bounds")
        buses[key] = row

    live = [i for i in buses if buses[i][3] != 4]
    idx = {i: j for j, i in enumerate(live)}
    if len(live) < 2:
        raise ValueError("expected at least two active buses")
    kv = np.array([buses[i][2] for i in live])
    vm = np.array([[buses[i][10], buses[i][9]] for i in live])
    slack = next((idx[i] for i in live if buses[i][3] == 3), 0)
    voltage = (
        kv * np.array([buses[i][7] for i in live]) * np.exp(1j * np.deg2rad([buses[i][8] for i in live]))
    )
    seen = set()

    def register(kind, identifier, status, *ends):
        bus = tuple(_id(x) for x in ends)
        if kind in ("L", "T"):
            # CKT identifies the physical branch across both equipment
            # tables and both orientations. Preserve source direction in flows.
            if len(identifier) > 2 or bus[0] == bus[1]:
                raise ValueError("invalid RAW circuit identifier or self-loop")
            key = ("branch", tuple(sorted(bus)), identifier)
        else:
            key = (kind, bus, identifier)
        on = _status(status)
        if not identifier or key in seen:
            raise ValueError(f"empty or duplicate RAW {kind} identifier")
        seen.add(key)
        if any(i not in buses or (on and i not in idx) for i in bus):
            raise ValueError(f"unknown or inactive bus of RAW {kind}")
        return on

    demand = np.zeros(len(live), complex)
    shunt = np.zeros_like(demand)
    for record in tables["LOAD"]:
        r = _fields(record, 14, (1,))
        if any(r[7:11]):
            raise ValueError("RAW loads must be constant power")
        if register("load", r[1], r[2], r[0]):
            demand[idx[int(r[0])]] += complex(r[5], r[6])
    for record in tables["FIXED SHUNT"]:
        r = _fields(record, 5, (1,))
        if register("fixed shunt", r[1], r[2], r[0]):
            shunt[idx[int(r[0])]] += complex(r[3], r[4])
    frozen = 0
    for record in tables["SWITCHED SHUNT"]:
        r = _fields(record, range(10, 27, 2), (8,))
        if register("switched shunt", "1", r[3], r[0]):
            shunt[idx[int(r[0])]] += 1j * r[9]
            frozen += 1

    generators = []
    for record in tables["GENERATOR"]:
        r = _fields(record, 28, (1,))
        if not register("generator", r[1], r[14], r[0]):
            continue
        if r[26] not in (0, 1):
            raise ValueError("unsupported RAW generator reactive control")
        generators.append(r)
    if not generators:
        raise ValueError("no online RAW generator")
    gen_ids = np.array([f"B{int(r[0])}-G{r[1]}" for r in generators])
    gen_bus = np.array([idx[int(r[0])] for r in generators])
    dispatch = np.array([complex(r[2], r[3]) for r in generators])
    pg = np.array([[r[17], r[16]] for r in generators]) / base
    qg = np.array([[r[5], r[4]] for r in generators]) / base
    target = dispatch.real
    costs = np.column_stack((np.full(len(target), base**2), -2 * base * target, target**2))

    branches = []
    corrections = 0
    cz1_nomv_mismatches = 0
    for kind, source_rows in (
        ("L", _lines(tables["BRANCH"])),
        ("T", _transformers(tables, buses, base, go_ratings)),
    ):
        for i, j, identifier, status, z, yf, yt, tap, rate, factor, nomv_mismatch in source_rows:
            if not register(kind, identifier, status, i, j):
                continue
            if rate < 0:
                raise ValueError("negative RAW permanent rating")
            label = f"{kind}-{int(i)}-{int(j)}-{identifier}"
            branches.append((label, idx[int(i)], idx[int(j)], z, yf, yt, tap, rate, kind == "L"))
            corrections += int(factor != 1)
            cz1_nomv_mismatches += int(nomv_mismatch)
    if not branches:
        raise ValueError("no closed RAW branches")
    labels, f, t, z, yf, yt, tap, rate, line = map(np.asarray, zip(*branches))
    ends = np.column_stack((f, t))
    # Each current limit is expressed in MVA at its own nominal voltage.
    # The shared MVA rating remains available to the elastic diagnostic solve.
    current = np.full((len(rate), 2), np.inf)
    power = np.full_like(current, np.inf)
    as_current = np.where(line, line_current, xf_current)
    current_rows = (rate > 0) & as_current
    power_rows = (rate > 0) & ~as_current
    current[current_rows] = 1000 * rate[current_rows, None] / (np.sqrt(3) * kv[ends[current_rows]])
    power[power_rows] = rate[power_rows, None]
    shared = rate * np.where(as_current, vm[ends, 0].min(axis=1), 1)
    grid = Grid.from_pi(
        name="RAW33",
        base_mva=base,
        slack=slack,
        shunt=shunt / base,
        vm=vm,
        generator_bus=gen_bus,
        pg=pg,
        qg=qg,
        costs=costs,
        fr=f,
        to=t,
        impedance=z,
        y_fr=yf,
        y_to=yt,
        tap=np.abs(tap),
        shift=np.angle(tap),
        rate=shared / base,
    )
    zbase = kv[t] ** 2 / base
    shunt_si = shunt / kv**2
    if not np.isfinite(shunt_si).all() or not np.isfinite(zbase).all() or (zbase <= 0).any():
        raise ValueError("invalid RAW electrical base")
    equipment = _Branches(
        ids=labels,
        fr=f,
        to=t,
        z=z * zbase,
        y1=yf / zbase,
        y2=yt / zbase,
        ratio=kv[t] / kv[f] / tap,
        measured=np.full(power.shape, np.nan + 1j * np.nan),
    )
    assumptions = {
        "reference_bus": str(live[slack]),
        "isolated_buses": len(buses) - len(live),
        "generator_targets": "fixed status, rectangular P and Q limits, squared MW departure from PG",
        "voltage_bounds": "NVLO and NVHI",
        "rating_convention": "GO C1/C2" if go_ratings else "RAW header",
        "line_rating": "current at nominal kV" if line_current else "MVA",
        "transformer_rating": "current at nominal kV" if xf_current else "MVA",
        "zero_rating": "unrated",
        "transformer_controls": "fixed WINDV1 and ANG1",
        "nonunity_impedance_corrections": corrections,
        "cz1_nomv_mismatches": cz1_nomv_mismatches,
        "switched_shunts_at_binit": frozen,
    }
    nominal = IidmCase(
        grid=grid,
        bounds=np.tile([-4 * np.pi * grid.nb, 4 * np.pi * grid.nb], (grid.ne, 1)),
        demand=np.r_[demand.real, demand.imag] / base,
        bus_ids=np.asarray(live, dtype=str),
        generator_ids=gen_ids,
        branches=equipment,
        nominal_kv=kv,
        shunt_siemens=shunt_si,
        target_mw=target,
        current_limit_a=current,
        apparent_limit_mva=power,
        active_limit_mw=np.full_like(current, np.inf),
        source_voltage_kv=voltage,
        source_generation_mva=dispatch,
        source_demand_mva=demand,
        svc_limits_siemens=np.empty((0, 2)),
        assumptions=assumptions,
    )
    return IidmStudy(nominal, {}, []).with_terminal_limits()
