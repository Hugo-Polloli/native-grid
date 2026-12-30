"""Pair cold AC solves at the same scheduled P and controlled voltages.

Run from native_grid with PYTHONPATH=python. Parsing, construction of the
static network and result extraction are outside the clock. Each backend
initializes voltages and assembles and factors its own Newton systems.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import bmat, coo_matrix, diags
from scipy.sparse.linalg import splu

from native_grid import OpfPoint, PowerFlow, read_matpower
from check_power_flow import audit


def scipy_solver(g, pf):
    """Sparse polar Newton with SuperLU and a squared-voltage linear start."""
    n = g.nb
    f, t = g.f_idx, g.t_idx
    pq, free = pf.kinds == 1, pf.kinds != 3

    def matrix(a, b, c, d):
        return coo_matrix((np.r_[a, b, c, d], (np.r_[f, f, t, t], np.r_[f, t, f, t])),
                          shape=(n, n)).tocsc()

    y = matrix(g.Gff + 1j*g.Bff, g.Gft + 1j*g.Bft,
               g.Gtf + 1j*g.Btf, g.Gtt + 1j*g.Btt) + diags(g.gs_pu + 1j*g.bs_pu)
    spec = pf.p_spec + 1j*pf.q_spec

    def reduced(angle, mag):
        return bmat([[angle.real[free][:, free], mag.real[free][:, pq]],
                     [angle.imag[pq][:, free], mag.imag[pq][:, pq]]], format="csc")

    def rhs(s):
        return np.r_[s.real[free], s.imag[pq]]

    def initial():
        inv_t2 = 1 / g.tap_ratio**2
        series = 1 / (g.r_pu - 1j*g.x_pu)
        w, z = -1j*series, 0.5*series
        own = z - 0.5j*g.b_pu
        angle = matrix(w, -w, -w, w)
        mag = matrix(own*inv_t2, -z, -z*inv_t2, own) + diags(g.gs_pu - 1j*g.bs_pu)
        s = spec - mag @ (pf.vm_set**2 * ~pq)
        np.add.at(s, f, w * g.shift_rad)
        np.add.at(s, t, -w * g.shift_rad)
        x = splu(reduced(angle, mag)).solve(rhs(s))
        theta, vm = np.zeros(n), pf.vm_set.copy()
        theta[free] = x[:n-1]
        vm[pq] = np.sqrt(np.clip(x[n-1:], .65, 1.55))
        return vm * np.exp(1j*theta)

    def newton(v, cap):
        s = v * (y @ v).conj()
        r = rhs(spec - s)
        for k in range(cap+1):
            if np.max(np.abs(r)) <= 1.e-10:
                return k, v
            if k == cap:
                break
            own = diags(s)
            z = diags(v) @ (y @ diags(v)).conj()
            a = reduced(1j*(own-z), own+z)
            x = splu(a).solve(r)
            theta, dv = np.zeros(n), np.zeros(n)
            theta[free], dv[pq] = x[:n-1], x[n-1:]
            alpha = 1.
            while alpha >= 1./4096:
                if np.all(1 + alpha*dv > 0):
                    trial = v * (1 + alpha*dv) * np.exp(1j*alpha*theta)
                    st = trial * (y @ trial).conj()
                    rt = rhs(spec - st)
                    if rt @ rt < (1. - 1.e-4*alpha) * (r @ r) or np.max(np.abs(rt)) <= 1.e-10:
                        v, s, r = trial, st, rt
                        break
                alpha *= .5
            else:
                break
        raise RuntimeError("SciPy Newton failed to converge")

    def solve():
        k, v = newton(initial(), 40)
        # Compare solutions on their distance from the scheduled slack P.
        def difference(u):
            return abs((u*(y@u).conj()).real[pf.slack] - pf.p_spec[pf.slack])

        if difference(v) > 1.e-5 and k < 40:
            w = 1 / (g.x_pu*g.tap_ratio)
            a = matrix(w, -w, -w, w)
            r = pf.p_spec - g.gs_pu
            np.add.at(r, f, w*g.shift_rad)
            np.add.at(r, t, -w*g.shift_rad)
            angle = np.zeros(n)
            angle[free] = splu(a[free][:, free]).solve(r[free])
            u = np.where(pq, 1., pf.vm_set)*np.exp(1j*angle)
            extra, other = newton(u, 40-k)
            k += extra
            if difference(other) < difference(v):
                v = other
        return k, v

    return solve


def powsybl_network(case, pf):
    """Map the pi model to an IIDM network, with one control per generator bus."""
    import pandas as pd
    import pypowsybl.loadflow as lf
    import pypowsybl.network as pn

    g = case.grid
    n = g.nb
    bus = case.bus[case.bus_rows]
    kv = bus[:, 9]
    if np.any(kv <= 0):
        raise ValueError("the IIDM conversion needs positive nominal voltages")
    levels = np.array([f"VL{i}" for i in range(n)])
    ids = np.array([f"B{i}" for i in range(n)])
    net = pn.create_empty("PGLib")
    net.create_substations(id=["S"])
    net.create_voltage_levels(id=levels, substation_id=["S"]*n,
                              topology_kind=["BUS_BREAKER"]*n, nominal_v=kv)
    net.create_buses(id=ids, voltage_level_id=levels)

    loads = np.flatnonzero((bus[:, 2] != 0) | (bus[:, 3] != 0))
    net.create_loads(id=[f"L{i}" for i in loads], voltage_level_id=levels[loads],
                     bus_id=ids[loads], p0=bus[loads, 2], q0=bus[loads, 3])
    sh = np.flatnonzero((bus[:, 4] != 0) | (bus[:, 5] != 0))
    if len(sh):
        names = [f"SH{i}" for i in sh]
        net.create_shunt_compensators(
            pd.DataFrame(dict(id=names, voltage_level_id=levels[sh], bus_id=ids[sh],
                              section_count=1, model_type="LINEAR")).set_index("id"),
            pd.DataFrame(dict(id=names, g_per_section=bus[sh, 4]/kv[sh]**2,
                              b_per_section=bus[sh, 5]/kv[sh]**2,
                              max_section_count=1)).set_index("id"))
    gen = np.flatnonzero(pf.kinds != 1)
    units = case.gen[case.gen_rows]
    by_id = {int(row[0]): i for i, row in enumerate(bus)}
    sites = np.array([by_id[int(i)] for i in units[:, 0]])
    net.create_generators(
        id=[f"G{i}" for i in gen], bus_id=ids[gen], voltage_level_id=levels[gen],
        target_p=pf.p_spec[gen]*g.base_mva + bus[gen, 2],
        target_q=pf.q_spec[gen]*g.base_mva + bus[gen, 3],
        min_p=np.bincount(sites, units[:, 9], minlength=n)[gen],
        max_p=np.bincount(sites, units[:, 8], minlength=n)[gen],
        voltage_regulator_on=[True]*len(gen), target_v=pf.vm_set[gen]*kv[gen])
    f, t = g.f_idx, g.t_idx
    tap = (g.tap_ratio != 1) | (g.shift_rad != 0)
    xfmr = tap | (kv[f] != kv[t])
    zb = kv[t]**2 / g.base_mva

    def terminals(ix):
        return dict(id=[f"E{i}" for i in ix],
                    voltage_level1_id=levels[f[ix]], voltage_level2_id=levels[t[ix]],
                    bus1_id=ids[f[ix]], bus2_id=ids[t[ix]], r=g.r_pu[ix]*zb[ix], x=g.x_pu[ix]*zb[ix])

    lines = np.flatnonzero(~xfmr)
    if len(lines):
        half = .5*g.b_pu[lines]/zb[lines]
        net.create_lines(**terminals(lines), g1=np.zeros(len(lines)), g2=np.zeros(len(lines)),
                         b1=half, b2=half)
    tr = np.flatnonzero(xfmr)
    if len(tr):
        net.create_2_windings_transformers(**terminals(tr), rated_u1=kv[f[tr]], rated_u2=kv[t[tr]],
                                           g=np.zeros(len(tr)), b=g.b_pu[tr]/zb[tr])
    tc = np.flatnonzero(tap)
    if len(tc):
        names = [f"E{i}" for i in tc]
        net.create_phase_tap_changers(
            pd.DataFrame(dict(id=names, tap=0, regulating=False)).set_index("id"),
            pd.DataFrame(dict(id=names, g=0., b=0., r=0., x=0., rho=1/g.tap_ratio[tc],
                              alpha=-np.rad2deg(g.shift_rad[tc]))).set_index("id"))

    slack = net.get_bus_breaker_view_buses().loc[ids[pf.slack], "bus_id"]
    settings = {
        "slackBusSelectionMode": "NAME", "slackBusesIds": str(slack),
        "referenceBusSelectionMode": "FIRST_SLACK",
        "generatorsWithZeroMwTargetAreNotStarted": "false",
        "minNominalVoltageTargetVoltageCheck": "0.0",
        "minNominalVoltageRealisticVoltageCheck": "0.0",
        "disableInconsistentVoltageControls": "false",
        "disableVoltageControlOfGeneratorsOutsideActivePowerLimits": "false",
        "voltageRemoteControl": "false", "useActiveLimits": "false",
        "voltageInitModeOverride": "NONE", "stateVectorScalingMode": "MAX_VOLTAGE_CHANGE",
        "maxNewtonRaphsonIterations": "40", "networkCacheEnabled": "false",
        "newtonRaphsonStoppingCriteriaType": "PER_EQUATION_TYPE_CRITERIA",
        "newtonRaphsonConvEpsPerEq": "1.0E-10",
        "maxActivePowerMismatch": str(g.base_mva*1.e-10),
        "maxReactivePowerMismatch": str(g.base_mva*1.e-10),
    }
    params = lf.Parameters(
        voltage_init_mode=lf.VoltageInitMode.DC_VALUES,
        transformer_voltage_control_on=False, phase_shifter_regulation_on=False,
        shunt_compensator_voltage_control_on=False, use_reactive_limits=False,
        distributed_slack=False, read_slack_bus=False, write_slack_bus=True,
        twt_split_shunt_admittance=True, provider_parameters=settings)
    return net, params, slack, ids, kv


def powsybl_solver(case, pf):
    import pypowsybl.loadflow as lf

    net, params, slack, ids, kv = powsybl_network(case, pf)

    def solve():
        components = lf.run_ac(net, params)
        comp = components[0]
        if len(components) != 1 or comp.status.name != "CONVERGED" or comp.reference_bus_id != slack:
            raise RuntimeError(str(comp))
        return comp.iteration_count, None

    def extract():
        bb = net.get_bus_breaker_view_buses().loc[ids]
        return bb.v_mag.to_numpy()/kv * np.exp(1j*np.deg2rad(bb.v_angle.to_numpy()))

    return solve, extract


def run(path, points, repeats, powsybl):
    case = read_matpower(path, formulation="pglib")
    if points is None:
        point = case.solve(tol=1.e-9)["point"]
    else:
        with np.load(points / (path.stem + ".npz"), allow_pickle=False) as archive:
            point = OpfPoint(**{k: archive[k] for k in ("x", "lam_x", "lam_g", "angle")})
    if point is None or not case.audit(point, tol=1e-6)["ok"]:
        raise ValueError("uncertified dispatch")
    pf = PowerFlow(case, dispatch=point)
    n = case.grid.nb
    angles = point.x[n:2*n]
    ref = point.x[:n]*np.exp(1j*(angles-angles[pf.slack]))

    def native():
        result = pf.solve()
        if not result.ok:
            raise RuntimeError(result.status)
        return result.iterations, result.voltage

    methods = [("native", native, None), ("SuperLU", scipy_solver(case.grid, pf), None)]
    if powsybl:
        methods.append(("OpenLoadFlow", *powsybl_solver(case, pf)))
    for i in range(repeats+1):
        for name, solve, extract in methods:
            start = perf_counter()
            steps, v = solve()
            ms = (perf_counter()-start)*1000
            if extract is not None:
                v = extract()
            mismatch = audit(case, v, pf.p_spec, pf.q_spec, pf.kinds, pf.vm_set,
                             va_ref=np.zeros(n))["mismatch"]
            distance = float(np.max(np.abs(v-ref)))
            print(json.dumps(dict(case=path.stem, backend=name, repeat=i, steps=int(steps),
                                  ms=ms, mismatch=mismatch, phasor_distance=distance)), flush=True)
            if not (mismatch < 1.e-9 and distance < 1.e-6):
                raise ValueError(f"{name} did not reach the matched root")
        methods = methods[1:] + methods[:1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--points", type=Path, help="directory of saved OPF point arrays")
    parser.add_argument("--repeats", type=int, default=5, help="timed trials after one warm-up")
    parser.add_argument("--powsybl", action="store_true", help="also run PyPowSyBl OpenLoadFlow")
    args = parser.parse_args()
    for path in args.cases:
        run(path, args.points, args.repeats, args.powsybl)


if __name__ == "__main__":
    main()
