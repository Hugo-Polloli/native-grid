"""Independently reconstruct terminal currents and powers for saved GO RAW or IIDM points."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from profile33 import parse


def audit(study, record):
    c = study.nominal
    g, b = c.grid, c.branches
    assert record["bus_ids"] == c.bus_ids.tolist()
    assert record["generator_ids"] == c.generator_ids.tolist()
    assert record["branch_ids"] == b.ids.tolist()

    def decode(field):
        a = np.asarray(record[field])
        assert a.shape[-1] == 2 and np.isfinite(a).all()
        return a[..., 0] + 1j * a[..., 1]

    V, S, reported = [decode(k) for k in ("voltage_kv", "generation_mva", "branch_mva")]
    amps = np.asarray(record["branch_current_a"])
    assert all(np.isfinite(v).all() for v in (V, S, reported, amps))
    assert record["ok"] and record["kkt"] < 1.0e-7
    f, t = b.fr, b.to
    a, beta, Y = b.ratio, b.ratio.conj(), 1.0 / b.z
    G11 = a * beta * (Y + b.y1)
    G12 = -beta * Y
    G21 = -a * Y
    G22 = Y + b.y2
    vf = V[f].copy()
    vt = V[t].copy()
    vf[f < 0] = (-G12 / G11 * vt)[f < 0]
    vt[t < 0] = (-G21 / G22 * vf)[t < 0]
    J = np.column_stack([G11 * vf + G12 * vt, G21 * vf + G22 * vt])
    energized = np.column_stack([f, t]) >= 0
    assert np.max(abs(J[~energized]), initial=0.0) < 1.0e-8
    J[~energized] = 0.0
    M = np.column_stack([vf, vt]) * J.conj()
    A = 1000 * abs(J) / math.sqrt(3.0)
    branch_err = float(np.max(abs(reported - M)))
    current_err = float(np.max(abs(A - amps)))
    assert branch_err < 1.0e-5 and current_err < 1.0e-4, (branch_err, current_err)
    active, residual = [np.zeros(g.nb, np.complex128) for _ in range(2)]
    np.add.at(active, g.gen_bus_idx, S)
    for side, nodes in enumerate((f, t)):
        idx = nodes >= 0
        np.add.at(residual, nodes[idx], M[idx, side])
    p, q = np.split(c.demand, 2)
    delta = active - (p + 1j * q) * g.base_mva - V * (V * c.shunt_siemens).conj() - residual
    assert set(record["voltage_load_mva"]) == {a.name for a in study.loads}
    for load in study.loads:
        vm = abs(V[load.bus]) / c.nominal_kv[load.bus]
        ref = complex(
            *[
                math.fsum(t * vm ** (2.0 * e) for t, e in zip(coef, pow))
                for coef, pow in zip(load.coefficients, load.powers)
            ]
        )
        assert abs(ref - complex(*record["voltage_load_mva"][load.name])) < 1.0e-7
        delta[load.bus] -= ref - load.nominal
    mismatch = float(abs(delta).max())
    violation = lambda x: float(np.max(x, initial=0.0))
    excess = lambda l, x, u: max(violation(l - x), violation(x - u))
    gen = max(
        excess(g.pg_min, S.real / g.base_mva, g.pg_max),
        excess(g.qg_min, S.imag / g.base_mva, g.qg_max),
    )
    voltage = excess(g.vm_min, abs(V) / c.nominal_kv, g.vm_max)
    thermal = max(
        violation(abs(M) - c.apparent_limit_mva),
        violation(abs(M.real) - c.active_limit_mw),
    )
    i = violation(A - c.current_limit_a)
    k = len(c.svc_limits_siemens)
    svc = 0.0
    if k:
        factor = abs(V[g.gen_bus_idx[-k:]]) ** 2
        svc = excess(
            c.svc_limits_siemens[:, 0] * factor,
            S.imag[-k:],
            c.svc_limits_siemens[:, 1] * factor,
        )
    obj = math.fsum((S.real - c.target_mw) ** 2)
    assert abs(obj - record["squared_redispatch_mw2"]) <= 1.0e-8 * max(1.0, obj)
    assert (
        mismatch < 1.0e-5 and max(gen, voltage) < 1.0e-5 and i < 1.0e-3 and thermal < 1.0e-4 and svc < 1.0e-4
    ), (mismatch, gen, voltage, i, thermal, svc)
    return dict(
        pq_mva=mismatch,
        gen_pu=gen,
        v_pu=voltage,
        current_a=i,
        rating_mva=thermal,
        svc_mvar=svc,
        flow_replay_mva=branch_err,
        current_replay_a=current_err,
        kkt=record["kkt"],
    )


def numeric(x):
    return type(x) in (float, int) and math.isfinite(x)


def currents(doc, p):
    raw = parse(p, go_ratings=True)
    attrs = doc["assumptions"]
    assert attrs["cz1_nomv_mismatches"] == raw["cz1_nomv_mismatches"]
    assert attrs["nonunity_impedance_corrections"] == raw["nonunity"]
    volts = {
        int(i): complex(*u) / raw["buses"][int(i)]["kv"]
        for i, u in zip(doc["bus_ids"], doc["voltage_kv"], strict=True)
    }
    assert len(volts) == len(doc["bus_ids"]) and set(volts) == raw["active_buses"]
    assert set(doc["branch_ids"]) == set(raw["branch"]) and len(doc["branch_ids"]) == len(raw["branch"])
    peak = 0.0
    rating = 0.0
    for name, pair, flow in zip(doc["branch_ids"], doc["branch_current_a"], doc["branch_mva"], strict=True):
        assert len(pair) == 2 and all(numeric(v) and v >= 0 for v in pair) and len(flow) == 2
        b = raw["branch"][name]
        i, j = b["i"], b["j"]
        vi, vj = volts[i], volts[j]
        a = b["tap"]
        series = (vi / a - vj) / b["z"]
        fi = series / a.conjugate() + vi * b["yf"]
        fj = vj * b["yt"] - series
        for bus, snap, amp, current in zip((i, j), flow, pair, (fi, fj), strict=True):
            kv = raw["buses"][bus]["kv"]
            export = 1000 * abs(current) * raw["base"] / (math.sqrt(3) * kv)
            peak = max(peak, abs(export - amp))
            assert abs(complex(*snap) - raw["base"] * volts[bus] * current.conjugate()) <= 1.0e-5
            if b["rate"] > 0:
                usage = raw["base"] * abs(current) * (1.0 if b["kind"] == "line" else abs(volts[bus]))
                rating = max(rating, usage - b["rate"])
    assert peak < 1.0e-5 and rating <= 1.0e-4, (p, peak, rating)
    return peak, rating


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("solution", type=Path)
    parser.add_argument("--formulation", choices=["iidm", "raw33"], required=True)
    parser.add_argument("--raw-shunts", choices=["steps", "continuous"])
    parser.add_argument("--solved-controls", action="store_true")
    parser.add_argument("--terminal-limits", action="store_true")
    args = parser.parse_args()
    flags = ["--formulation", args.formulation]
    if args.formulation == "iidm":
        flags += [
            "--component",
            "0",
            "--voltage-band-pu",
            "0.8",
            "1.2",
            "--reactive-band-mvar",
            "-5000",
            "5000",
            "--hvdc-setpoints",
            "--fix-unbounded-generators",
        ]
    else:
        flags += ["--raw-go-ratings"]
    if args.raw_shunts:
        flags += ["--raw-shunts", args.raw_shunts]
    if args.terminal_limits:
        flags += ["--terminal-limits"]
    if args.solved_controls:
        flags += ["--solved-controls"]
    result = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-m",
                "native_grid",
                str(args.source),
                *flags,
                "--verify-solution",
                str(args.solution),
            ]
        )
    )
    data = args.solution.read_bytes()
    assert result["ok"] and result["stage"] == "verified"
    assert result["solution_sha256"] == hashlib.sha256(data).hexdigest()
    assert result["input_sha256"] == hashlib.sha256(args.source.read_bytes()).hexdigest()
    record = json.loads(data)
    if args.formulation == "iidm":
        from native_grid.iidm_devices import read_iidm_study

        study = read_iidm_study(
            args.source,
            synchronous_component=0,
            voltage_band_pu=(0.8, 1.2),
            reactive_band_mvar=(-5e3, 5e3),
            control_svcs=True,
            hvdc_setpoints=True,
            fix_unbounded_generators=True,
            solved_controls=args.solved_controls,
            terminal_limits=args.terminal_limits,
        )
        result["independent"] = audit(study, record)
    else:
        err, rate = currents(record, args.source)
        result["independent"] = dict(current_error_a=err, excess_mva=rate)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    main()
