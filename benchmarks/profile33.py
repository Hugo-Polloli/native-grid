# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Independent PSS/E revision 33 RAW decoder (no PowSyBl or native-grid imports)."""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path


_SUPPORTED_SECTIONS = {
    "BUS",
    "GENERATOR",
    "FIXED SHUNT",
    "LOAD",
    "BRANCH",
    "TRANSFORMER",
    "SWITCHED SHUNT",
    "IMPEDANCE CORRECTION",
    "AREA",
    "ZONE",
    "OWNER",
}


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pairs(values):
    if len(values) % 2 != 0:
        raise ValueError("expected even-length impedance correction pairs")
    return zip(values[::2], values[1::2])


def parse(path: str | Path, *, go_ratings: bool = False) -> dict:
    """Parse a revision 33 RAW file independently of native_grid.

    In strict mode (go_ratings=False), both CZ=1 and CZ=2 require matching
    winding nominal voltages (NOMV1/NOMV2 equal to 0 or the connected bus
    base kV), and ratings follow the RAW header flags (XFRRAT, NXFRAT).
    In GO mode (go_ratings=True), lines use current and transformers use MVA,
    and CZ=1 accepts mismatched nonnegative NOMV1/NOMV2 without voltage-base
    rescaling (per GO Challenge 1 App. C.8 / Challenge 2 App. B.9) while
    counting active affected transformers in ``cz1_nomv_mismatches``.
    """
    if type(go_ratings) is not bool:
        raise TypeError("go_ratings must be a boolean")

    rows = collections.defaultdict(list)
    section = "BUS"
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        header_line = handle.readline().partition("/")[0]
        case = next(csv.reader([header_line], quotechar="'", delimiter=",", skipinitialspace=True))
        if len(case) < 6 or int(float(case[0])) != 0 or int(float(case[2])) != 33:
            raise ValueError("expected a complete revision 33 RAW case")
        base = float(case[1])
        if not math.isfinite(base) or base <= 0.0:
            raise ValueError("expected positive RAW MVA base")
        handle.readline()
        handle.readline()
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped or stripped.upper() == "Q":
                continue
            if stripped.startswith("0 /") or stripped.startswith("0/"):
                marker = stripped.partition("/")[2].upper().replace(",", " ").split("BEGIN ")
                section = marker[-1].removesuffix(" DATA").strip() if len(marker) == 2 else None
                continue
            cells = next(csv.reader([stripped], quotechar="'", delimiter=",", skipinitialspace=True))
            if not cells:
                continue
            rows[section].append(cells)

    unsupported = set(rows) - _SUPPORTED_SECTIONS
    if unsupported:
        raise ValueError(f"unsupported RAW sections: {sorted(unsupported)}")

    buses = {}
    for r in rows["BUS"]:
        bus_id = int(float(r[0]))
        if bus_id in buses:
            raise ValueError(f"duplicate RAW bus {bus_id}")
        status = int(float(r[3]))
        if status not in (1, 2, 3, 4):
            raise ValueError(f"invalid RAW bus status {status}")
        buses[bus_id] = dict(
            kv=float(r[2]),
            status=status,
            v=float(r[7]),
            angle=float(r[8]),
            vhi=float(r[9]),
            vlo=float(r[10]),
        )
    live = {i for i, b in buses.items() if b["status"] != 4}

    load = collections.defaultdict(complex)
    shunt = collections.defaultdict(complex)
    for r in rows["LOAD"]:
        if not int(float(r[2])):
            continue
        if any(float(v) != 0.0 for v in r[7:11]):
            raise ValueError("RAW loads must be constant power")
        load[int(float(r[0]))] += complex(float(r[5]), float(r[6]))
    for r in rows["FIXED SHUNT"]:
        if int(float(r[2])):
            shunt[int(float(r[0]))] += complex(float(r[3]), float(r[4]))
    swsh = collections.defaultdict(float)
    for r in rows["SWITCHED SHUNT"]:
        if int(float(r[3])):
            swsh[int(float(r[0]))] += float(r[9])

    gen = {}
    for r in rows["GENERATOR"]:
        if not int(float(r[14])):
            continue
        bus_id = int(float(r[0]))
        key = f"B{bus_id}-G{r[1].strip()}"
        if key in gen:
            raise ValueError(f"duplicate RAW generator {key}")
        gen[key] = dict(
            bus=bus_id,
            p0=float(r[2]),
            q0=float(r[3]),
            pmin=float(r[17]),
            pmax=float(r[16]),
            qmin=float(r[5]),
            qmax=float(r[4]),
        )

    branches = {}
    for r in rows["BRANCH"]:
        if not int(float(r[13])):
            continue
        i, j = int(float(r[0])), int(float(r[1]))
        name = f"L-{i}-{j}-{r[2].strip()}"
        if name in branches:
            raise ValueError(f"duplicate RAW branch {name}")
        half_b = float(r[5]) / 2.0
        branches[name] = dict(
            i=i,
            j=j,
            z=complex(float(r[3]), float(r[4])),
            yf=complex(float(r[9]), float(r[10]) + half_b),
            yt=complex(float(r[11]), float(r[12]) + half_b),
            rate=float(r[6]),
            tap=1.0,
            table=0,
            kind="line",
        )

    corr = {}
    for r in rows["IMPEDANCE CORRECTION"]:
        data = [(float(x), float(y)) for x, y in _pairs(r[1:]) if float(y) != 0.0]
        if len(data) < 2 or any(a[0] >= b[0] for a, b in zip(data, data[1:])):
            raise ValueError(f"invalid RAW impedance correction table {r[0]}")
        corr[int(float(r[0]))] = data

    tr = rows["TRANSFORMER"]
    if len(tr) % 4 != 0:
        raise ValueError("expected four records per two-winding transformer")
    nonunity_count = 0
    cz1_nomv_mismatches = 0
    for h in range(0, len(tr), 4):
        r, z, w, v = tr[h : h + 4]
        cw, cz, cm = int(float(r[4])), int(float(r[5])), int(float(r[6]))
        if int(float(r[2])) != 0 or cw != 1 or cm != 1 or cz not in (1, 2) or float(v[0]) != 1.0:
            raise ValueError("expected two windings with CW=CM=1, CZ=1 or 2 and unit WINDV2")
        i, j = int(float(r[0])), int(float(r[1]))
        if i not in buses or j not in buses:
            raise ValueError(f"unknown bus on RAW transformer {i}-{j}")
        nom1, nom2 = float(w[1]), float(v[1])
        if not (math.isfinite(nom1) and math.isfinite(nom2)) or nom1 < 0.0 or nom2 < 0.0:
            raise ValueError("nonfinite or negative RAW winding nominal voltage")
        mismatch = (nom1 not in (0.0, buses[i]["kv"])) or (nom2 not in (0.0, buses[j]["kv"]))
        if mismatch:
            if cz == 2:
                raise ValueError("CZ=2 requires matching winding and bus voltage bases")
            if not go_ratings:
                raise ValueError(
                    "CZ=1 requires matching winding and bus voltage bases unless go_ratings=True"
                )
        if cz == 2 and (not math.isfinite(float(z[2])) or float(z[2]) <= 0.0):
            raise ValueError("nonpositive RAW winding MVA base")
        if not int(float(r[11])):
            continue
        name = f"T-{i}-{j}-{r[3].strip()}"
        if name in branches:
            raise ValueError(f"duplicate RAW branch {name}")
        tap, deg = float(w[0]) / float(v[0]), float(w[2])
        th = math.radians(deg)
        ratio = tap * complex(math.cos(th), math.sin(th))
        tab = int(float(w[13]))
        mode = abs(int(float(w[6])))
        scale = 1.0
        if tab:
            if mode not in (1, 3) or tab not in corr:
                raise ValueError("unsupported or missing RAW impedance correction")
            points = corr[tab]
            x = tap if mode == 1 else deg
            if not points[0][0] <= x <= points[-1][0]:
                raise ValueError("transformer outside impedance correction domain")
            for (a, lo), (b, hi) in zip(points, points[1:]):
                if a <= x <= b:
                    scale = lo + (hi - lo) * (x - a) / (b - a)
                    break
            nonunity_count += int(scale != 1.0)
        zh = complex(float(z[0]), float(z[1]))
        if cz == 2:
            ohm = zh * buses[j]["kv"] ** 2 / float(z[2])
            zh = ohm / (buses[j]["kv"] ** 2 / base)
        elif mismatch:
            cz1_nomv_mismatches += 1
        branches[name] = dict(
            i=i,
            j=j,
            z=zh * scale,
            yf=complex(float(r[7]), float(r[8])),
            yt=0j,
            rate=float(w[3]),
            tap=ratio,
            table=tab,
            kind="transformer",
            impedance_scale=scale,
            cz1_nomv_mismatch=mismatch,
        )

    line_current = True if go_ratings else int(float(case[4])) > 0
    transformer_current = False if go_ratings else int(float(case[3])) > 0
    return dict(
        buses=buses,
        active_buses=live,
        gen=gen,
        branch=branches,
        load=load,
        shunt=shunt,
        swsh=swsh,
        nonunity=nonunity_count,
        cz1_nomv_mismatches=cz1_nomv_mismatches,
        base=base,
        line_current=line_current,
        transformer_current=transformer_current,
        go_ratings=go_ratings,
    )


def profile(parsed: dict) -> dict:
    return dict(
        buses=len(parsed["buses"]),
        connected_buses=len(parsed["active_buses"]),
        on_generators=len(parsed["gen"]),
        in_service_branches=len(parsed["branch"]),
        switched_shunts=len(parsed["swsh"]),
        switch_mvar=sum(abs(v) for v in parsed["swsh"].values()),
        impedance_corrections=parsed["nonunity"],
        cz1_nomv_mismatches=parsed["cz1_nomv_mismatches"],
        rate_unlimited=sum(v["rate"] == 0.0 for v in parsed["branch"].values()),
        zero_vlo_count=sum(b["vlo"] <= 0.0 for b in parsed["buses"].values()),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path, help="revision 33 RAW files")
    parser.add_argument(
        "--raw-go-ratings",
        action="store_true",
        help="use GO C1/C2 rating convention and accept CZ=1 NOMV mismatches without rescaling",
    )
    args = parser.parse_args(argv)
    failed = False
    for path in args.cases:
        try:
            record = dict(
                case=str(path),
                input_sha256=sha(path),
                ok=True,
                **profile(parse(path, go_ratings=args.raw_go_ratings)),
            )
        except Exception as exc:
            failed = True
            record = dict(case=str(path), ok=False, error=str(exc))
        print(json.dumps(record), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
