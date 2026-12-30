"""Single-slack AC outage adapters. All engines restart at the intact phasors."""
from __future__ import annotations

import numpy as np

from bench_pf_pair import powsybl_network

TOL = 1e-10
MAX_STEPS = 40


class LightSimBatch:
    """Map all pi branches to LSGrid, with transformer taps on the sending side."""

    def __init__(self, case, pf, threads, limits=False, *, static_pivot=False):
        import lightsim2grid.lightsim2grid_cpp as ls

        g = case.grid
        self.base = g.base_mva
        tr = (g.tap_ratio != 1.) | (g.shift_rad != 0.)
        lines, xf = np.flatnonzero(~tr), np.flatnonzero(tr)
        self.order = np.r_[lines, xf]
        self.ids = np.argsort(self.order)
        model = ls.LSGrid()
        model.set_sn_mva(self.base)
        model.init_bus(g.nb, 1, case.bus[case.bus_rows, 9], len(lines), len(xf))
        f, t = g.f_idx.astype(np.int32), g.t_idx.astype(np.int32)
        h = .5j*g.b_pu[lines]
        model.init_powerlines_full(g.r_pu[lines], g.x_pu[lines], h, h, f[lines], t[lines])
        if len(xf):
            model.init_trafo(g.r_pu[xf], g.x_pu[xf], 1j*g.b_pu[xf], g.tap_ratio[xf],
                             np.rad2deg(g.shift_rad[xf]), [True]*len(xf), f[xf], t[xf], True)
        sh = np.flatnonzero((g.gs_pu != 0) | (g.bs_pu != 0)).astype(np.int32)
        if len(sh):
            model.init_shunt(g.gs_pu[sh]*self.base, -g.bs_pu[sh]*self.base, sh)
        pq = np.flatnonzero(pf.kinds == 1).astype(np.int32)
        ctrl = np.flatnonzero(pf.kinds != 1).astype(np.int32)
        model.init_loads(-pf.p_spec[pq]*self.base, -pf.q_spec[pq]*self.base, pq)
        ref = int(np.flatnonzero(ctrl == pf.slack).item())
        qmin, qmax = np.full(len(ctrl), -1.e12), np.full(len(ctrl), 1.e12)
        if limits:
            pv = ctrl != pf.slack
            qmin[pv] = pf.q_min[ctrl[pv]]*self.base
            qmax[pv] = pf.q_max[ctrl[pv]]*self.base
        model.init_generators_full(pf.p_spec[ctrl]*self.base, pf.vm_set[ctrl],
                                   pf.q_spec[ctrl]*self.base, [True]*len(ctrl), qmin, qmax, ctrl)
        model.set_gen_slack_weight(ref, 1.)
        model.set_gen_can_join_slack(ref, True)
        model.set_angle_ref_bus(pf.slack)
        model.set_uniform_voltage_start(False)
        suffix = "KLUStaticPivot" if static_pivot else "KLU"
        algorithm = f"NRSing_{suffix}"
        if limits:
            model.clear_outer_loops()
            model.add_outer_loop(ls.ReactiveLimits(
                max_pq_pv_switch=MAX_STEPS, max_reactive_power_mismatch=TOL,
                mismatch_base_mva=float(self.base), robust_mode=False))
            model.set_outer_loop_driver_params(ls.OuterLoopDriverParams(
                max_outer_iterations=MAX_STEPS, min_realistic_voltage=0.,
                max_realistic_voltage=10., min_nominal_voltage_realistic_check=0.,
                voltage_remote_control_robust_mode=False))
            algorithm = f"NROuter_{suffix}"
        model.change_algorithm(algorithm)
        model.deactivate_result_computation()
        self.ca = ls.ContingencyAnalysisCPP(model, False)
        self.ca.change_algorithm(algorithm)
        self.ca.nb_thread = threads
        self.ca.reuse_base_case = True
        self.ca.init_from_n_powerflow = True
        self.ca.handle_disconnected_grid = False
        self.ca.uniform_voltage_start = False

    def batch(self, cuts, base, volts, status):
        ca = self.ca
        ca.clear()
        for i in self.ids[cuts]:
            ca.add_n1(int(i))
        # The C++ result order can differ from both registration and MATPOWER order.
        rows = self.order[np.array([i for i, in ca.my_defaults()], dtype=int)]
        if not np.array_equal(np.sort(rows), cuts):
            raise RuntimeError("incorrect LightSim contingency mapping")
        # ContingencyAnalysis takes MVA. The direct Newton API takes per unit.
        ca.compute(base.copy(), MAX_STEPS, self.base*TOL)
        ok = np.asarray(ca.converged_mask(), dtype=bool)
        status[rows] = np.where(ok, "converged", "no convergence")
        volts[rows[ok]] = np.asarray(ca.get_voltages())[ok]


class OpenLoadFlowBatch:
    """Use one monitored security analysis per group of branch outages."""

    def __init__(self, case, pf, threads, limits=False, *, monitor_buses=True):
        import pandas as pd
        import pypowsybl.loadflow as lf
        import pypowsybl.security as security

        self.monitor_buses = bool(monitor_buses)
        self.net, params, _, ids, self.kv = powsybl_network(case, pf)
        params.voltage_init_mode = lf.VoltageInitMode.PREVIOUS_VALUES
        self.bids = self.net.get_bus_breaker_view_buses().loc[ids, "bus_id"].to_numpy()
        params.provider_parameters = {
            **params.provider_parameters,
            "maxVoltageMismatch": str(TOL),
            "maxAngleMismatch": str(TOL),
            "maxNewtonRaphsonIterations": str(MAX_STEPS),
        }
        if limits:
            # IIDM represents the load separately, so its limits are gross Mvar.
            gen = np.flatnonzero(pf.kinds == 2)
            demand = case.bus[case.bus_rows, 3]
            qlo = pf.q_min*case.grid.base_mva + demand
            qhi = pf.q_max*case.grid.base_mva + demand
            self.net.create_minmax_reactive_limits(
                id=[f"G{i}" for i in gen], min_q=qlo[gen], max_q=qhi[gen])
            # A narrow constant range can disable the IIDM voltage regulator.
            # Keep both limits flat over the entire feasible P interval and
            # target. Only a point below Pmin widens the equipment range.
            narrow = gen[(qhi[gen] - qlo[gen] <= 1.) & (qhi[gen] > qlo[gen])]
            if narrow.size:
                names = [f"G{i}" for i in narrow]
                src = self.net.get_generators().loc[names]
                low = np.minimum(src.min_p, src.target_p).to_numpy() - 1.
                high = np.maximum(src.max_p, src.target_p).to_numpy() + 1.
                p = np.column_stack((low-1., low, high))
                q1 = np.repeat(qlo[narrow, None], 3, 1)
                q2 = np.repeat(qhi[narrow, None], 3, 1)
                q2[:, 0] += 5.
                self.net.create_curve_reactive_limits(
                    id=np.repeat(names, 3), p=p.ravel(), min_q=q1.ravel(), max_q=q2.ravel())
            params.use_reactive_limits = True
            params.provider_parameters = {
                **params.provider_parameters,
                "reactiveRangeCheckMode": "MAX",
                "reactiveLimitsMaxPqPvSwitch": str(MAX_STEPS),
                "maxOuterLoopIterations": str(MAX_STEPS),
                "voltageRemoteControlRobustMode": "false",
            }
        self.security = security
        self.buses = pd.Index([f"B{i}" for i in range(pf.n)])
        self.levels = [f"VL{i}" for i in range(pf.n)]
        self.parameters = security.Parameters(
            load_flow_parameters=params,
            provider_parameters={"threadCount": str(threads), "contingencyPropagation": "false"},
        )

    def batch(self, cuts, base, volts, status):
        self.net.update_buses(id=self.bids, v_mag=self.kv*np.abs(base), v_angle=np.rad2deg(np.angle(base)))
        names = [f"C{i}" for i in cuts]
        analysis = self.security.create_analysis()
        for k, name in zip(cuts, names, strict=True):
            analysis.add_single_element_contingency(f"E{k}", name)
        if self.monitor_buses:
            analysis.add_postcontingency_monitored_elements(contingency_ids=names, voltage_level_ids=self.levels)
        result = analysis.run_ac(self.net, self.parameters)
        if result.pre_contingency_result.status.name != "CONVERGED":
            raise RuntimeError("OpenLoadFlow failed at the intact point")
        post = result.post_contingency_results
        ok = np.array([post[name].status.name == "CONVERGED" for name in names])
        status[cuts] = np.where(ok, "converged", "no convergence")
        if not self.monitor_buses:
            return
        block = result.bus_results
        if not len(block) and not ok.any():
            return
        index = block.index
        bpos = index.names.index("bus_id")
        cpos = index.names.index("contingency_id")
        buses = self.buses.get_indexer(index.levels[bpos])[index.codes[bpos]]
        which = np.array([int(s[1:]) for s in index.levels[cpos]])[index.codes[cpos]]
        if (buses < 0).any() or not np.isin(which, cuts).all():
            raise RuntimeError("unknown bus or contingency in OpenLoadFlow results")
        voltages = block.v_mag.to_numpy()/self.kv[buses] * np.exp(1j*np.deg2rad(block.v_angle.to_numpy()))
        volts[which, buses] = voltages
        if not np.isfinite(volts[cuts[ok]]).all():
            raise RuntimeError("incomplete post-contingency voltages")
