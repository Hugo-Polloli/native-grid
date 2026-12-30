# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Comprehensive end-to-end test suite for all 5 unified `native-grid` 2.0 engines
against PGLib-OPF grids (`14_ieee`, `118_ieee`, `300_ieee`, `1888_rte`).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from native_grid import (
    C3_CONTROL_PHASE,
    C3_CONTROL_SHUNT,
    C3_CONTROL_TAP,
    NG_FEAT_BATCH_OPF,
    NG_FEAT_BUS_PQ_SOFT,
    NG_FEAT_C3_MULTI_PERIOD_OTS,
    NG_FEAT_AC_PI_REFINEMENT,
    NG_FEAT_TERMINAL_LIMITS,
    NG_FEAT_POWER_FLOW,
    NG_FEAT_SELECTED_INV,
    NG_FEAT_DC_LODF,
    NG_FEAT_DISCRETE_EX,
    NG_FEAT_HVDC,
    NG_FEAT_MP_EXTENDED,
    ArrowheadScopfSolver,
    BatchN1Solver,
    BatchOpfSolver,
    BusPqTcrpConfig,
    C3DiscreteControlConfig,
    C3ShuntSpecs,
    C3TransformerSpecs,
    DcLodfScreener,
    DiscreteControlHelper,
    EnergyWindowConfig,
    HvdcConfig,
    MpBlockTridiagSolver,
    OpfSolver,
    OtsAnalyzer,
    ThermalTcrpConfig,
    VoltageTcrpConfig,
    assemble_multi_period_bus_shunts,
    audit_ac_opf,
    build_mp_scenario,
    compute_multi_period_sensitivities,
    connected_components,
    exact_kkt_sensitivities,
    find_bridges,
    get_library,
    load_matpower,
    make_scopf_coupling,
    project_c3_shunts_from_q_mismatch,
    rank_multi_period_c3_moves,
    recompute_admittance_c3,
    recompute_multi_period_admittance_c3,
    select_c3_greedy_batch_steps,
)

NATIVE_GRID_ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = Path(os.environ.get("NATIVE_GRID_PGLIB", NATIVE_GRID_ROOT / "cases"))
ALL_CASES = ["14_ieee", "118_ieee", "300_ieee", "1888_rte"]


def _case_path(stem: str) -> Path:
    p = CASES_DIR / f"pglib_opf_case{stem}.m"
    assert p.exists(), f"Missing PGLib test case: {p}. Run tools/fetch_cases.py or set NATIVE_GRID_PGLIB."
    return p


@pytest.fixture(scope="module")
def loaded_cases():
    out = {}
    for stem in ALL_CASES:
        out[stem] = load_matpower(_case_path(stem))
    return out


# ============================================================================
# 0. C ABI Version & Pure-Rust Topology / Tarjan Bridges
# ============================================================================


def test_ffi_abi_and_topology(loaded_cases):
    lib = get_library()
    assert int(lib.ng_abi_version()) == 3

    for stem in ALL_CASES:
        g, _, _ = loaded_cases[stem]
        assert connected_components(g.nb, g.f_idx, g.t_idx) == 1
        bridges = find_bridges(g.nb, g.f_idx, g.t_idx)
        assert bridges.shape == (g.ne,)
        assert bridges.dtype == np.bool_
        # Spot check: removing a bridge must disconnect the grid, removing a non-bridge keeps 1 component
        b_idx = np.flatnonzero(bridges)
        nb_idx = np.flatnonzero(~bridges)
        assert nb_idx.size > 0
        if b_idx.size > 0:
            e = int(b_idx[0])
            mask = np.ones(g.ne, dtype=bool)
            mask[e] = False
            assert connected_components(g.nb, g.f_idx[mask], g.t_idx[mask]) > 1
        e_ok = int(nb_idx[0])
        mask_ok = np.ones(g.ne, dtype=bool)
        mask_ok[e_ok] = False
        assert connected_components(g.nb, g.f_idx[mask_ok], g.t_idx[mask_ok]) == 1


# ============================================================================
# 1. Single-Period Hard AC-OPF (`native-grid-core`)
# ============================================================================


@pytest.mark.parametrize("stem", ALL_CASES)
def test_single_period_hard_ac_opf(stem, loaded_cases):
    g, bounds, demand = loaded_cases[stem]
    solver = OpfSolver(g, bounds)
    res = solver.solve(demand)
    assert res["ok"], f"Hard AC-OPF failed on {stem}: {res['audit']}"
    au = res["audit"]
    assert au["kkt"] < 1e-5
    assert au["pf"] < 1e-6
    assert au["ineq"] < 1e-5
    assert au["angle_violation"] <= 1e-9
    assert np.isfinite(au["cost"]) and au["cost"] > 0.0


# ============================================================================
# 2. Single-Period 2-Tier Elastic TCRP AC-OPF (`native-grid-core`)
# ============================================================================


@pytest.mark.parametrize("stem", ALL_CASES)
def test_single_period_elastic_tcrp_thermal_and_voltage(stem, loaded_cases):
    g_orig, bounds, demand = loaded_cases[stem]
    # Stress thermal ratings so rated corridors hit elastic TCRP slacks cleanly
    g = g_orig.copy()
    rate_scale = 0.80 if stem == "1888_rte" else 0.55
    if np.any(g.has_rate_mask):
        g.rate_a = np.where(g.has_rate_mask, g.rate_a * rate_scale, g.rate_a)
        g.rate_a_sq = g.rate_a**2

    th_cfg = ThermalTcrpConfig(
        tier1_width=50.0,
        tier1_slope_per_mva=5000.0,
        tier2_slope_per_mva=50000.0,
        tier1_width_mode="mva",
        enabled=True,
    )
    v_cfg = VoltageTcrpConfig(
        tier1_width_pu=0.02,
        tier1_slope_per_pu=500000.0,
        tier2_slope_per_pu=5000000.0,
        enabled=True,
    )
    solver = OpfSolver(g, bounds, thermal_tcrp=th_cfg, voltage_tcrp=v_cfg)
    res = solver.solve(demand)
    assert res["ok"], f"Elastic TCRP AC-OPF failed on {stem}: {res['audit']}"
    au = res["audit"]
    assert au["kkt"] < 1e-5
    assert au["pf"] < 1e-6
    assert au["ineq"] < 1e-5
    assert res["thermal_slacks"] is not None and res["thermal_slacks"].shape == (g.ne, 4)
    assert res["voltage_slacks"] is not None and res["voltage_slacks"].shape == (g.nb, 10)
    assert au["total_cost"] >= au["cost"]


# ============================================================================
# 3. Zero-Rebuild Batched SIMD N-1 Engine (`native-grid-scopf::batch_n1`)
# ============================================================================


@pytest.mark.parametrize("stem", ALL_CASES)
def test_batched_simd_n1_all_modes_and_audit(stem, loaded_cases):
    g, bounds, demand = loaded_cases[stem]
    batch = BatchN1Solver(g, bounds, n_threads=4)
    st = batch.stats()
    assert st["total_blocks"] >= g.nb

    base = batch.solve_base(demand)
    assert base["ok"] and base["kkt"] < 1e-5

    bridges = find_bridges(g.nb, g.f_idx, g.t_idx)
    non_bridges = np.flatnonzero(~bridges)
    # Test up to 16 non-bridging contingencies per grid across Scalar, SIMD-4, SIMD-8, and Auto
    k_test = min(16, int(non_bridges.size))
    cuts = non_bridges[:k_test]

    res_scalar = batch.solve_n1(demand, base, cuts, mode=BatchN1Solver.MODE_SCALAR, return_solutions=True)
    res_simd4 = batch.solve_n1(demand, base, cuts, mode=BatchN1Solver.MODE_SIMD4, return_solutions=True)
    res_simd8 = batch.solve_n1(demand, base, cuts, mode=BatchN1Solver.MODE_SIMD8, return_solutions=True)
    res_auto = batch.solve_n1(demand, base, cuts, mode=BatchN1Solver.MODE_AUTO, return_solutions=False)

    assert res_scalar["n_converged"] > 0
    assert res_simd4["n_converged"] == res_scalar["n_converged"]
    assert res_simd8["n_converged"] == res_scalar["n_converged"]
    assert res_auto["n_converged"] == res_scalar["n_converged"]

    # Independently audit converged contingencies with pure-Rust audit_ac_opf and check Scalar/SIMD-8 parity
    checked = 0
    for idx in range(k_test):
        if not res_scalar["ok"][idx]:
            continue
        cut = int(cuts[idx])
        g_c, b_c, pt_sc = batch.unpack_contingency_point(res_scalar, idx, cut)
        au_sc = audit_ac_opf(g_c, pt_sc, demand, b_c)
        assert au_sc["ok"], f"Scalar N-1 audit failed on {stem} cut={cut}: {au_sc}"

        _, _, pt_s8 = batch.unpack_contingency_point(res_simd8, idx, cut)
        au_s8 = audit_ac_opf(g_c, pt_s8, demand, b_c)
        assert au_s8["ok"], f"SIMD-8 N-1 audit failed on {stem} cut={cut}: {au_s8}"

        # Exact cost parity between Scalar and SIMD-8 wavefront
        rel_cost = abs(au_sc["cost"] - au_s8["cost"]) / max(abs(au_sc["cost"]), 1.0)
        assert rel_cost < 1e-4, f"{stem} cut={cut}: scalar={au_sc['cost']} vs simd8={au_s8['cost']}"
        checked += 1
        if checked >= 4:
            break
    assert checked > 0


# ============================================================================
# 4. Exact Coupled Block-Arrowhead Schur AC-SCOPF (`native-grid-scopf::arrowhead`)
# ============================================================================


@pytest.mark.parametrize("stem", ["14_ieee", "118_ieee", "300_ieee"])
def test_arrowhead_rejects_bad_scenario_tables(stem, loaded_cases):
    g, bounds, demand = loaded_cases[stem]
    for cuts, gens, ramps in [
        ([g.ne], [0], [0.1]), ([-2], [0], [0.1]), ([0.5], [0], [0.1]),
        ([0], [g.ng], [0.1]), ([0], [1, 1], [0., 0.]),
        ([0], [0], []), ([0], [0], [-0.1]), ([0], [0], [np.nan]),
    ]:
        with pytest.raises(ValueError):
            ArrowheadScopfSolver(g, bounds, demand, cuts, gens, ramps)


@pytest.mark.parametrize("stem", ["14_ieee", "118_ieee", "300_ieee"])
def test_arrowhead_schur_preventive_and_corrective_scopf(stem, loaded_cases):
    g, bounds, demand = loaded_cases[stem]
    # Pick 4 AC-feasible non-bridging contingencies via Batched N-1 first
    batch = BatchN1Solver(g, bounds, n_threads=4)
    base_b = batch.solve_base(demand)
    assert base_b["ok"]
    bridges = find_bridges(g.nb, g.f_idx, g.t_idx)
    non_bridges = np.flatnonzero(~bridges)[:16]
    n1_res = batch.solve_n1(demand, base_b, non_bridges, mode=BatchN1Solver.MODE_AUTO, return_solutions=False)
    feasible_cuts = [int(non_bridges[i]) for i in range(len(non_bridges)) if n1_res["ok"][i]][:4]
    assert len(feasible_cuts) >= 2

    # Base N-0 cost reference
    base_opf = OpfSolver(g, bounds).solve(demand)
    assert base_opf["ok"]
    base_cost = base_opf["audit"]["cost"]

    # Corrective AC-SCOPF (10% ramp band)
    cg_c, cd_c = make_scopf_coupling(g, mode="corrective", ramp_frac=0.10)
    sc_corr = ArrowheadScopfSolver(g, bounds, demand, feasible_cuts, cg_c, cd_c, emerg_mult=1.0, n_threads=4)
    res_corr = sc_corr.solve(max_iter=180, tol=1e-7)
    assert res_corr["ok"], f"Corrective Arrowhead SCOPF failed on {stem}: {res_corr['audit']}"
    assert res_corr["audit"]["kkt"] < 1e-5
    assert res_corr["audit"]["cpl_viol"] < 1e-6

    # Preventive AC-SCOPF (delta = 0 on non-slack gens)
    cg_p, cd_p = make_scopf_coupling(g, mode="preventive")
    sc_prev = ArrowheadScopfSolver(g, bounds, demand, feasible_cuts, cg_p, cd_p, emerg_mult=1.0, n_threads=4)
    res_prev = sc_prev.solve(max_iter=180, tol=1e-7)
    assert res_prev["ok"], f"Preventive Arrowhead SCOPF failed on {stem}: {res_prev['audit']}"
    assert res_prev["audit"]["kkt"] < 1e-5
    assert res_prev["audit"]["cpl_viol"] < 1e-6

    # Physical cost ordering: Base N-0 <= Corrective SCOPF <= Preventive SCOPF (within solver tol)
    corr_cost = res_corr["audit"]["cost"]
    prev_cost = res_prev["audit"]["cost"]
    assert corr_cost >= base_cost - 1e-2 * max(abs(base_cost), 1.0)
    assert prev_cost >= corr_cost - 1e-2 * max(abs(corr_cost), 1.0)


# ============================================================================
# 5. Pure-Rust `MP-BlockTridiag` Multi-Period AC-OPF + BESS (`native-grid-mp`)
# ============================================================================


@pytest.mark.parametrize("stem,T", [("14_ieee", 24), ("118_ieee", 24), ("300_ieee", 12), ("1888_rte", 8)])
def test_mp_block_tridiag_multi_period_bess(stem, T, loaded_cases):
    g, bounds, demand = loaded_cases[stem]
    sc = build_mp_scenario(g, bounds, demand, T=T)
    solver = MpBlockTridiagSolver(sc)
    res = solver.solve(tol=1e-6, max_steps=240)
    assert res["ok"], f"MP-BlockTridiag failed on {stem} T={T}: {res['audit']}"
    au = res["audit"]
    assert au["kkt"] < 1e-5
    assert au["pf"] < 1e-6
    assert au["soc_err"] < 1e-6
    assert au["ramp_viol"] < 1e-5
    assert np.isfinite(au["cost"]) and au["cost"] > 0.0


# ============================================================================
# 6. AC-OTS Dual Sensitivity, SC-OTS Topology & Discrete Controls (`native-grid-ots`)
# ============================================================================


@pytest.mark.parametrize("stem", ALL_CASES)
def test_ots_dual_sensitivity_and_discrete_controls(stem, loaded_cases):
    g, bounds, demand = loaded_cases[stem]
    base = OpfSolver(g, bounds).solve(demand)
    assert base["ok"]
    pt = base["point"]

    ots = OtsAnalyzer(g)
    sens = ots.first_order_sensitivity(pt)
    assert sens["g_adm"].shape == (g.ne,)
    assert np.isfinite(sens["g_adm"]).all()
    assert np.isfinite(sens["g_full"]).all()

    bridges = ots.bridges()
    non_bridges = np.flatnonzero(~bridges)
    assert non_bridges.size > 0
    topo = ots.check_scots_topology([int(non_bridges[0])])
    assert topo["connected"] and not topo["opened_bridge"]

    # On 14_ieee and 118_ieee, verify exact finite-difference parity of O(|E|) g_adm & discrete tap/shunt!
    if stem in ("14_ieee", "118_ieee"):
        e_probe = int(non_bridges[np.argmax(np.abs(sens["g_adm"][non_bridges]))])
        eps = 1e-3
        g_p = g.copy()
        g_m = g.copy()
        for f_name in ("Gff", "Bff", "Gft", "Bft", "Gtt", "Btt", "Gtf", "Btf"):
            getattr(g_p, f_name)[e_probe] *= 1.0 + eps
            getattr(g_m, f_name)[e_probe] *= 1.0 - eps
        r_p = OpfSolver(g_p, bounds).solve(demand, tol=1e-7, damping=1e-8)
        r_m = OpfSolver(g_m, bounds).solve(demand, tol=1e-7, damping=1e-8)
        assert r_p["ok"] and r_m["ok"]
        fd = (r_p["audit"]["cost"] - r_m["audit"]["cost"]) / (2.0 * eps)
        rel = abs(fd - sens["g_adm"][e_probe]) / max(abs(fd), 1.0)
        assert rel < 1e-2, f"{stem} edge {e_probe}: fd={fd:.4f} vs g_adm={sens['g_adm'][e_probe]:.4f}"

    # Verify discrete Envelope Theorem sensitivities + admittance round-trip parity
    disc = DiscreteControlHelper(g)
    ds = disc.sensitivities(pt)
    assert ds["dj_dtap"].shape == (g.ne,) and np.isfinite(ds["dj_dtap"]).all()
    assert ds["dj_dphi"].shape == (g.ne,) and np.isfinite(ds["dj_dphi"]).all()
    assert ds["dj_dbs"].shape == (g.nb,) and np.isfinite(ds["dj_dbs"]).all()

    recomp = disc.recompute_admittance(g.tap_ratio, g.shift_rad)
    expected = np.column_stack((g.Gff, g.Bff, g.Gft, g.Bft, g.Gtt, g.Btt, g.Gtf, g.Btf))
    np.testing.assert_allclose(recomp[:, :8], expected, rtol=1e-12, atol=1e-12)


# ============================================================================
# 7. Wave 1B Extensions: ABI Features, Elastic Bus P/Q, HVDC, Warm-Start,
#    Extended MP-BlockTridiag, and Discrete Shunt Conductance Sensitivity
# ============================================================================


def test_explicit_native_library_must_exist(monkeypatch, tmp_path):
    from native_grid.ffi import find_library_path

    for path in (tmp_path, tmp_path / "missing"):
        monkeypatch.setenv("NATIVE_GRID_LIB", str(path))
        with pytest.raises(FileNotFoundError, match="NATIVE_GRID_LIB"):
            find_library_path()
    monkeypatch.chdir(tmp_path)
    test_file = tmp_path / "binary"
    test_file.write_bytes(b"placeholder")
    monkeypatch.setenv("NATIVE_GRID_LIB", "binary")
    assert find_library_path() == test_file.resolve()


def test_packaged_library_precedes_a_coincidental_local_target(monkeypatch, tmp_path):
    from native_grid import ffi

    monkeypatch.delenv("NATIVE_GRID_LIB", raising=False)
    monkeypatch.setattr(ffi, "PKG_ROOT", tmp_path)
    name = ffi._default_lib_name()
    local = tmp_path / "target" / "release" / name
    bundle = tmp_path / "site-packages" / "native_grid" / name
    monkeypatch.setattr(ffi, "__file__", str(bundle.parent / "ffi.py"))
    local.parent.mkdir(parents=True)
    local.touch()
    assert ffi.find_library_path() == local
    bundle.parent.mkdir(parents=True)
    bundle.touch()
    assert ffi.find_library_path() == bundle
    monkeypatch.setenv("NATIVE_GRID_LIB", str(local))
    assert ffi.find_library_path() == local


def test_abi_features_and_discrete_gs_and_c3_admittance(loaded_cases):
    lib = get_library()
    assert int(lib.ng_abi_version()) == 3
    expected_feats = (
        NG_FEAT_BUS_PQ_SOFT
        | NG_FEAT_HVDC
        | NG_FEAT_MP_EXTENDED
        | NG_FEAT_DISCRETE_EX
        | NG_FEAT_BATCH_OPF
        | NG_FEAT_DC_LODF
        | NG_FEAT_C3_MULTI_PERIOD_OTS
        | NG_FEAT_AC_PI_REFINEMENT
        | NG_FEAT_TERMINAL_LIMITS
    )
    assert expected_feats == 0x1FF
    if hasattr(lib, "ng_pf_create"):
        expected_feats |= NG_FEAT_POWER_FLOW
        assert all(hasattr(lib, "ng_pf_" + name) for name in ("destroy", "solve", "fault", "impedance"))
    if lib.ng_abi_features() & NG_FEAT_SELECTED_INV:
        expected_feats |= NG_FEAT_SELECTED_INV
        assert hasattr(lib, "ng_lodf_leverage")
    assert int(lib.ng_abi_features()) == expected_feats

    g, bounds, demand = loaded_cases["14_ieee"]
    base = OpfSolver(g, bounds).solve(demand, tol=1e-8, damping=1e-8)
    assert base["ok"]
    pt = base["point"]

    ds = DiscreteControlHelper(g).sensitivities(pt)
    assert "dj_dgs" in ds and ds["dj_dgs"].shape == (g.nb,) and np.isfinite(ds["dj_dgs"]).all()

    # Exact tuple helper parity
    t3 = exact_kkt_sensitivities(g, pt)
    t4 = exact_kkt_sensitivities(g, pt, include_gs=True)
    assert len(t3) == 3 and len(t4) == 4
    np.testing.assert_array_equal(t4[3], ds["dj_dgs"])

    # Finite-difference parity of dj_dgs on a non-slack bus
    b_probe = 3
    eps = 1e-4
    gp, gm = g.copy(), g.copy()
    gp.gs_pu[b_probe] += eps
    gm.gs_pu[b_probe] -= eps
    rp = OpfSolver(gp, bounds).solve(demand, tol=1e-8, damping=1e-8)
    rm = OpfSolver(gm, bounds).solve(demand, tol=1e-8, damping=1e-8)
    assert rp["ok"] and rm["ok"]
    fd_gs = (rp["audit"]["cost"] - rm["audit"]["cost"]) / (2.0 * eps)
    rel = abs(fd_gs - ds["dj_dgs"][b_probe]) / max(abs(fd_gs), 1.0)
    assert rel < 1e-3, f"fd_gs={fd_gs:.4f} vs dj_dgs={ds['dj_dgs'][b_probe]:.4f}"

    # C3 asymmetric admittance parity on symmetric pi network
    z_sq = g.r_pu**2 + g.x_pu**2
    g_sr = g.r_pu / z_sq
    b_sr = -g.x_pu / z_sq
    zeros = np.zeros(g.ne, dtype=np.float64)
    rate_sq = np.where(g.has_rate_mask, g.rate_a_sq, np.inf)
    c3_lines = recompute_admittance_c3(
        g_sr, b_sr, g.b_pu, zeros, zeros, zeros, zeros, g.tap_ratio, g.shift_rad, rate_sq
    )
    expected = np.column_stack((g.Gff, g.Bff, g.Gft, g.Bft, g.Gtt, g.Btt, g.Gtf, g.Btf))
    np.testing.assert_allclose(c3_lines[:, :8], expected, rtol=1e-12, atol=1e-12)


def test_single_period_bus_pq_slacks_hvdc_and_warm_start(loaded_cases):
    g_orig, bounds, demand = loaded_cases["14_ieee"]

    # 1. Elastic Bus P/Q slacks recover an overloaded / infeasible demand cleanly
    d_over = demand.copy()
    d_over[: g_orig.nb] *= 2.5
    d_over[g_orig.nb :] *= 2.5
    pq_cfg = BusPqTcrpConfig.from_c3(c_p=1e5, c_q=1e5, dt=1.0)
    s_pq = OpfSolver(g_orig, bounds, bus_pq_tcrp=pq_cfg)
    r_pq = s_pq.solve(d_over)
    assert r_pq["ok"], f"Elastic bus P/Q failed: {r_pq['audit']}"
    assert r_pq["bus_pq_slacks"] is not None and r_pq["bus_pq_slacks"].shape == (g_orig.nb, 16)
    assert r_pq["audit"]["max_bus_p_mismatch_pu"] > 0.1
    assert r_pq["audit"]["bus_p_penalty"] > 0.0
    assert r_pq["audit"]["kkt"] < 1e-5

    # 2. Native C3 lossless HVDC link + warm-start re-solve
    hvdc = HvdcConfig.from_c3(
        f_idx=[0],
        t_idx=[13],
        pdc_ub=[0.50],
        q_fr_min=[-0.25],
        q_fr_max=[0.25],
        q_to_min=[-0.25],
        q_to_max=[0.25],
    )
    s_dc = OpfSolver(g_orig, bounds, hvdc=hvdc)
    r_dc = s_dc.solve(demand, tol=1e-7)
    assert r_dc["ok"], f"HVDC AC-OPF failed: {r_dc['audit']}"
    assert r_dc["hvdc_sol"] is not None and r_dc["hvdc_sol"].shape == (1, 6)
    assert r_dc["hvdc_aux"] is not None and r_dc["hvdc_aux"].shape == (1, 8)
    assert r_dc["audit"]["fb_hvdc"] < 1e-5

    # Warm-started solve from converged solution should converge in very few iterations
    r_ws = s_dc.solve(demand, tol=1e-7, warm_start=r_dc["point"], hvdc_warm_start=r_dc["hvdc_sol"])
    assert r_ws["ok"] and r_ws["iters"] <= r_dc["iters"]
    assert abs(r_ws["audit"]["cost"] - r_dc["audit"]["cost"]) < 1e-3


def test_mp_block_tridiag_extended_c3_features(loaded_cases):
    g, bounds, demand = loaded_cases["14_ieee"]
    T = 6
    sc = build_mp_scenario(g, bounds, demand, T=T, n_bess=0)
    sc["dt_t"] = np.array([0.25, 0.25, 0.5, 0.5, 1.0, 1.0], dtype=np.float64)

    # Time-varying generator bounds (take one non-slack generator offline at t=2)
    gen_pb = np.zeros((T, g.ng, 6), dtype=np.float64)
    for t in range(T):
        gen_pb[t, :, 0] = g.pg_min
        gen_pb[t, :, 1] = g.pg_max
        gen_pb[t, :, 2] = g.qg_min
        gen_pb[t, :, 3] = g.qg_max
        gen_pb[t, :, 4] = g.c2
        gen_pb[t, :, 5] = g.c1
    gen_pb[2, 1, 0:4] = 0.0
    sc["gen_period_bounds"] = gen_pb

    # Asymmetric ramps
    ramp_dn_up = np.full((T - 1, g.ng, 2), np.inf, dtype=np.float64)
    free_idx = np.flatnonzero(g.free_pg_mask)
    for gi in free_idx:
        span = max(float(g.pg_max[gi] - g.pg_min[gi]), 0.1)
        ramp_dn_up[:, gi, 0] = 0.45 * span
        ramp_dn_up[:, gi, 1] = 0.55 * span
    sc["ramp_dn_up"] = ramp_dn_up

    # Time-varying switched bus shunts
    shunts_t = np.zeros((T, g.nb, 2), dtype=np.float64)
    for t in range(T):
        shunts_t[t, :, 0] = g.gs_pu
        shunts_t[t, :, 1] = g.bs_pu + (0.02 if t % 2 == 1 else 0.0)
    sc["bus_period_shunts"] = shunts_t

    # Elastic bus P/Q slacks + native HVDC + soft energy window on gen 0
    sc["bus_pq_tcrp"] = BusPqTcrpConfig.from_c3(c_p=5e4, c_q=5e4, dt=1.0)
    sc["hvdc"] = HvdcConfig.from_c3([0], [13], [0.40], [-0.2], [0.2], [-0.2], [0.2])
    sc["energy_windows"] = EnergyWindowConfig(
        gen_idx=np.array([0], dtype=np.int64),
        t_start=np.array([0], dtype=np.int64),
        t_end=np.array([T - 1], dtype=np.int64),
        e_min=np.array([-np.inf], dtype=np.float64),
        e_max=np.array([5.0], dtype=np.float64),
        c_e_lb=np.array([np.inf], dtype=np.float64),
        c_e_ub=np.array([1e4], dtype=np.float64),
    )

    solver = MpBlockTridiagSolver(sc)
    res = solver.solve(tol=1e-6, max_steps=260)
    assert res["ok"], f"Extended MP-BlockTridiag failed: {res['audit']}"
    au = res["audit"]
    assert au["kkt"] < 1e-5
    assert au["ramp_viol"] < 1e-5
    assert au["ewin_viol"] < 1e-5
    sol = res["sol"]
    assert abs(sol["pg"][2, 1]) < 1e-5, "Expected gen 1 offline at t=2"
    assert sol["hvdc_sol"].shape == (T, 1, 6)
    assert sol["bus_pq_slacks"].shape == (T, g.nb, 16)
    assert sol["energy_windows"].shape == (1, 4)

    # Warm-start re-solve from converged multi-period trajectory
    res_ws = solver.solve(tol=1e-6, max_steps=260, warm_start=sol)
    assert res_ws["ok"] and res_ws["audit"]["kkt"] < 1e-5


# ============================================================================
# 8. Wave 2 Extensions: In-Place OpfSolver Updates, Parallel BatchOpfSolver,
#    DcLodfScreener + SparseLodfMatrix, and Multi-Period C3 OTS Primitives
# ============================================================================


@pytest.mark.parametrize("stem", ["14_ieee", "118_ieee"])
def test_opf_solver_in_place_updates_zero_symbolic_rebuild(stem, loaded_cases):
    g, bounds, demand = loaded_cases[stem]
    solver = OpfSolver(g, bounds)
    plan_id_0 = solver.symbolic_plan_id()
    assert plan_id_0 != 0

    base = solver.solve(demand, tol=1e-8)
    assert base["ok"]

    # 1. In-place bus shunt update (zero SymbolicPlan rebuild)
    g_mod = g.copy()
    g_mod.gs_pu = g.gs_pu + 0.002
    g_mod.bs_pu = g.bs_pu + 0.03
    solver.update_bus_shunts(g_mod.gs_pu, g_mod.bs_pu)
    assert solver.symbolic_plan_id() == plan_id_0

    # 2. In-place branch admittance update (tap tweak on branch 0)
    new_tap = g.tap_ratio.copy()
    new_tap[0] = 1.03
    new_lines = DiscreteControlHelper(g_mod).recompute_admittance(new_tap, g.shift_rad)
    g_mod.Gff, g_mod.Bff, g_mod.Gft, g_mod.Bft, g_mod.Gtt, g_mod.Btt, g_mod.Gtf, g_mod.Btf = new_lines[:, :8].T
    g_mod.tap_ratio = new_tap
    solver.update_lines(new_lines, tap_ratio=new_tap)
    assert solver.symbolic_plan_id() == plan_id_0

    # 3. In-place generator cost & bound update + internal thread tuning
    g_mod.c1 = g.c1 * 1.05
    solver.update_gens(c1=g_mod.c1)
    solver.set_internal_threads(2)
    assert solver.symbolic_plan_id() == plan_id_0

    # Solve updated solver and verify exact parity against a fresh solver on g_mod
    res_upd = solver.solve(demand, tol=1e-8, warm_start=base["point"])
    assert res_upd["ok"] and res_upd["audit"]["kkt"] < 1e-6

    res_ref = OpfSolver(g_mod, bounds).solve(demand, tol=1e-8)
    assert res_ref["ok"]
    rel_cost = abs(res_upd["audit"]["cost"] - res_ref["audit"]["cost"]) / max(abs(res_ref["audit"]["cost"]), 1.0)
    assert rel_cost < 1e-6, f"{stem}: updated={res_upd['audit']['cost']} vs ref={res_ref['audit']['cost']}"


@pytest.mark.parametrize("branches", [[], [1, 4]])
def test_batch_unpack_keeps_terminal_order_and_owns_arrays(branches, loaded_cases):
    g, bounds, _ = loaded_cases["14_ieee"]
    batch = BatchOpfSolver(g, bounds)
    bus = np.arange(6 * g.nb, dtype=float).reshape(g.nb, 6)
    gen = np.arange(4 * g.ng, dtype=float).reshape(g.ng, 4) + 100
    thermal = np.arange(2 * g.ne, dtype=float).reshape(g.ne, 2) + 200
    angle = np.arange(g.ne, dtype=float) + 300
    tables = {"bus": bus[None], "gen": gen[None], "thermal": thermal[None], "angle_dual": angle[None]}
    mask = np.isin(np.arange(g.ne), branches)
    point = batch.unpack_point(tables, 0, rated_mask=mask)
    expected_x = np.r_[bus[:, 0], bus[:, 1], gen[:, 0], gen[:, 1]]
    expected_box = np.r_[bus[:, 4], bus[:, 5], gen[:, 2], gen[:, 3]]
    expected_rows = np.r_[bus[:, 2], bus[:, 3], thermal[branches, 0], thermal[branches, 1]]
    expected_angle = angle.copy()
    for table in tables.values():
        table.fill(np.nan)
    np.testing.assert_array_equal(point.x, expected_x)
    np.testing.assert_array_equal(point.lam_x, expected_box)
    np.testing.assert_array_equal(point.lam_g, expected_rows)
    np.testing.assert_array_equal(point.angle, expected_angle)


@pytest.mark.parametrize("stem", ["14_ieee", "118_ieee"])
def test_batch_opf_solver_b1_and_multi_period_parity(stem, loaded_cases):
    g, bounds, demand = loaded_cases[stem]
    hvdc = HvdcConfig.from_c3(
        f_idx=[0],
        t_idx=[g.nb - 1],
        pdc_ub=[0.35],
        q_fr_min=[-0.2],
        q_fr_max=[0.2],
        q_to_min=[-0.2],
        q_to_max=[0.2],
    )
    batch = BatchOpfSolver(g, bounds, hvdc=hvdc)
    pid0 = batch.symbolic_plan_id()
    assert pid0 != 0

    # 1. B=1 (single-period) solve parity with OpfSolver (both default & explicit num_threads=1)
    res_b1 = batch.solve_batch(demand, tol=1e-8)
    assert res_b1["n_periods"] == 1 and res_b1["all_ok"] and res_b1["n_converged"] == 1
    res_b1_t1 = batch.solve_batch(demand, tol=1e-8, num_threads=1)
    assert res_b1_t1["n_periods"] == 1 and res_b1_t1["all_ok"] and res_b1_t1["n_converged"] == 1
    np.testing.assert_allclose(res_b1_t1["bus"], res_b1["bus"], rtol=1e-12, atol=1e-12)
    assert batch.symbolic_plan_id() == pid0
    pt_b1 = batch.unpack_point(res_b1, 0)
    au_b1 = audit_ac_opf(g, pt_b1, demand, bounds, hvdc=hvdc, hvdc_sol=res_b1["hvdc"][0], hvdc_aux=res_b1["hvdc_aux"][0])
    assert au_b1["ok"] and au_b1["kkt"] < 1e-5

    ref_s1 = OpfSolver(g, bounds, hvdc=hvdc).solve(demand, tol=1e-8)
    assert ref_s1["ok"]
    rel_b1 = abs(au_b1["cost"] - ref_s1["audit"]["cost"]) / max(abs(ref_s1["audit"]["cost"]), 1.0)
    assert rel_b1 < 1e-5

    # 2. Multi-period T=6 batch with per-period loads, bus_shunts, lines, gens, hvdc_params,
    #    interleaved elastic bus P/Q & thermal TCRP (soft_period_mask), and warm starts
    T = 6
    nb, ne, ng = g.nb, g.ne, g.ng
    pd0, qd0 = demand[:nb], demand[nb:]
    mults = np.linspace(0.90, 1.10, T)
    loads_t = np.zeros((T, nb, 2), dtype=np.float64)
    shunts_t = np.zeros((T, nb, 2), dtype=np.float64)
    lines_t = np.zeros((T, ne, 9), dtype=np.float64)
    gens_t = np.zeros((T, ng, 7), dtype=np.float64)
    _, base_dc_params = hvdc.to_solver_arrays(None, g.cost_scale)
    hvdc_t = np.tile(base_dc_params[None, :, :], (T, 1, 1))
    disc = DiscreteControlHelper(g)

    for t in range(T):
        loads_t[t, :, 0] = pd0 * mults[t]
        loads_t[t, :, 1] = qd0 * mults[t]
        shunts_t[t, :, 0] = g.gs_pu
        shunts_t[t, :, 1] = g.bs_pu + 0.01 * (t - 2)
        tap_t = g.tap_ratio.copy()
        tap_t[0] = 1.0 + 0.005 * (t - 2)
        lines_t[t] = disc.recompute_admittance(tap_t, g.shift_rad)
        gens_t[t] = np.column_stack(
            (g.gen_bus_idx.astype(np.float64), g.pg_min, g.pg_max, g.qg_min, g.qg_max, g.c2 / g.cost_scale, g.c1 / g.cost_scale)
        )
        # Scale HVDC cap across periods
        cap_t = 0.25 + 0.05 * t
        hvdc_t[t, 0, 0] = -cap_t
        hvdc_t[t, 0, 1] = cap_t

    # Overload period t=3 to activate elastic bus P/Q slacks while other periods stay hard
    loads_t[3, :, 0] *= 2.2
    loads_t[3, :, 1] *= 2.2
    pq_cfg = BusPqTcrpConfig.from_c3(c_p=1e5, c_q=1e5, dt=1.0)
    soft_mask = np.array([0, 0, 0, 4, 0, 0], dtype=np.uint8)  # bit 2 = bus_pq only on t=3

    res_mp = batch.solve_batch(
        loads_t,
        bus_shunts=shunts_t,
        lines=lines_t,
        gens=gens_t,
        hvdc_params=hvdc_t,
        bus_pq_tcrp=pq_cfg,
        soft_period_mask=soft_mask,
        tol=1e-7,
        num_threads=4,
    )
    assert res_mp["all_ok"], f"{stem} batch failed: iters={res_mp['iters']}"
    assert res_mp["bus_pq_slacks"] is not None and res_mp["bus_pq_slacks"].shape == (T, nb, 16)
    assert float(np.max(np.abs(res_mp["bus_p_mismatch"][3]))) > 0.05
    # Verify zero leakage on hard periods (slacks must be zero)
    assert float(np.max(np.abs(res_mp["bus_p_mismatch"][0]))) == 0.0

    # Independently audit every single period with pure-Rust audit_ac_opf
    for t in range(T):
        gt = g.copy()
        gt.gs_pu = shunts_t[t, :, 0].copy()
        gt.bs_pu = shunts_t[t, :, 1].copy()
        gt.Gff, gt.Bff, gt.Gft, gt.Bft, gt.Gtt, gt.Btt, gt.Gtf, gt.Btf = lines_t[t, :, :8].T
        dem_t = np.r_[loads_t[t, :, 0], loads_t[t, :, 1]]
        hvdc_period = HvdcConfig.from_c3(
            [0], [nb - 1], [hvdc_t[t, 0, 1]], [-0.2], [0.2], [-0.2], [0.2]
        )
        pt_t = batch.unpack_point(res_mp, t)
        au_t = audit_ac_opf(
            gt,
            pt_t,
            dem_t,
            bounds,
            bus_pq_tcrp=pq_cfg if t == 3 else None,
            bus_pq_slacks=res_mp["bus_pq_slacks"][t] if t == 3 else None,
            hvdc=hvdc_period,
            hvdc_sol=res_mp["hvdc"][t],
            hvdc_aux=res_mp["hvdc_aux"][t],
        )
        assert au_t["ok"], f"{stem} t={t} batch audit failed: {au_t}"

    # Warm-started re-solve from converged trajectory
    res_ws = batch.solve_batch(
        loads_t,
        bus_shunts=shunts_t,
        lines=lines_t,
        gens=gens_t,
        hvdc_params=hvdc_t,
        bus_pq_tcrp=pq_cfg,
        soft_period_mask=soft_mask,
        init_bus=res_mp["bus"],
        init_gen=res_mp["gen"],
        init_thermal=res_mp["thermal"],
        init_hvdc=res_mp["hvdc"],
        tol=1e-7,
        num_threads=4,
    )
    assert res_ws["all_ok"]
    assert int(res_ws["iters"].sum()) <= int(res_mp["iters"].sum())

    # Also test BatchOpfSolver.from_raw constructor
    amin = np.where(g.non_slack_mask, -np.inf, 0.0)
    amax = np.where(g.non_slack_mask, np.inf, 0.0)
    raw_ends = np.column_stack((g.f_idx, g.t_idx))
    raw_buses = np.column_stack((g.gs_pu, g.bs_pu, g.vm_min, g.vm_max, amin, amax))
    raw_lines = np.column_stack(
        (g.Gff, g.Bff, g.Gft, g.Bft, g.Gtt, g.Btt, g.Gtf, g.Btf, np.where(g.has_rate_mask, g.rate_a_sq, np.inf))
    )
    raw_gens = np.column_stack(
        (g.gen_bus_idx.astype(np.float64), g.pg_min, g.pg_max, g.qg_min, g.qg_max, g.c2 / g.cost_scale, g.c1 / g.cost_scale)
    )
    raw_batch = BatchOpfSolver.from_raw(raw_ends, raw_buses, raw_lines, raw_gens, bounds=bounds)
    res_raw = raw_batch.solve_batch(demand, tol=1e-7)
    assert res_raw["all_ok"]


@pytest.mark.parametrize("stem", ["14_ieee", "118_ieee"])
def test_dc_lodf_screener_and_sparse_cache_parity(stem, loaded_cases):
    g, bounds, demand = loaded_cases[stem]
    scr = DcLodfScreener.from_grid(g)
    st = scr.stats()
    assert st["n_buses"] == g.nb and st["n_branches"] == g.ne and st["n_components"] == 1
    assert st["factor_nnz"] >= g.nb

    # Verify Tarjan bridges parity
    np.testing.assert_array_equal(scr.bridges(), find_bridges(g.nb, g.f_idx, g.t_idx))

    transfers = scr.all_branch_leverage()
    reference = scr.all_branch_leverage(by_solve=True)
    np.testing.assert_array_equal(transfers["status"], reference["status"])
    np.testing.assert_allclose(transfers["x_kk"], reference["x_kk"], rtol=0., atol=1e-12)
    for k in (0, g.ne // 2, g.ne - 1):
        column = scr.compute_lodf_column(k)
        assert transfers["status"][k] == column["status"]
        assert abs(transfers["x_kk"][k] - column["x_kk"]) < 1e-12
    assert abs(transfers["leverage"].sum() - g.nb + 1) < 1e-8

    # Verify DC power flow KCL and PTDF finite-difference parity
    p_inj = -demand[: g.nb].copy()
    slack = int(g.slack_idx[0])
    p_inj[slack] = -float(np.sum(p_inj) - p_inj[slack])
    theta, f0 = scr.solve_dc_flows(p_inj)
    assert abs(theta[slack]) < 1e-14
    net_out = np.bincount(g.f_idx, f0, minlength=g.nb) - np.bincount(g.t_idx, f0, minlength=g.nb)
    non_sl = np.arange(g.nb) != slack
    np.testing.assert_allclose(net_out[non_sl], p_inj[non_sl], atol=1e-10)

    b_from = 0 if slack != 0 else 1
    b_to = g.nb - 1 if slack != (g.nb - 1) else g.nb - 2
    ptdf = scr.compute_ptdf_transfer(b_from, b_to)
    p_pert = p_inj.copy()
    p_pert[b_from] += 1.0
    p_pert[b_to] -= 1.0
    _, f1 = scr.solve_dc_flows(p_pert)
    np.testing.assert_allclose(ptdf, f1 - f0, atol=1e-11)

    # Check LODF column on a non-bridge and on a bridge (if present)
    bridges = scr.bridges()
    non_bridges = np.flatnonzero(~bridges)
    nb_e = int(non_bridges[0])
    col = scr.compute_lodf_column(nb_e)
    assert col["status"] == DcLodfScreener.STATUS_ACTIVE
    assert abs(col["values"][nb_e] + 1.0) < 1e-14
    b_idx = np.flatnonzero(bridges)
    if b_idx.size > 0:
        b_col = scr.compute_lodf_column(int(b_idx[0]))
        assert b_col["status"] == DcLodfScreener.STATUS_ISLANDING
        assert np.all(b_col["values"] == 0.0)

    # Multi-period screening (T=6) with apparent-flow q_base + tight emergency limits
    T = 6
    ctgs = np.arange(min(g.ne, 32), dtype=np.uintp)
    scales = np.linspace(0.85, 1.25, T)
    f_base = np.outer(f0, scales)  # (E, T) branch-major
    q_base = np.abs(f_base) * 0.25
    s_max = np.maximum(np.max(np.abs(f_base), axis=1) * 0.85, 0.05)
    dt = np.array([0.25, 0.25, 0.5, 0.5, 1.0, 1.0], dtype=np.float64)

    rep = scr.screen_multi_period(
        ctgs, f_base, q_base=q_base, s_max_ctg=s_max, c_s=5000.0, dt=dt, top_m=24, num_threads=4
    )
    assert rep["n_periods"] == T and rep["n_contingencies"] == len(ctgs)
    assert rep["max_overload"].shape == (T, len(ctgs))
    assert rep["penalty_cost"].shape == (T, len(ctgs))
    assert rep["global_max_overload"] > 0.0
    assert rep["total_c3_penalty"] > 0.0
    assert abs(rep["total_c3_penalty"] - (rep["total_worst_penalty"] + rep["total_avg_penalty"])) < 1e-9
    assert len(rep["top_violations"]) > 0
    # Verify 6-tuple structure and descending overload ordering
    prev_ov = float("inf")
    for tup, det in zip(rep["top_violations"], rep["top_violations_detail"]):
        assert len(tup) == 6
        per, k_i, ob, mb, lv, ov = tup
        assert ov <= prev_ov + 1e-15
        prev_ov = ov
        assert det["period"] == per and det["contingency_idx"] == k_i and det["out_branch"] == ob
        assert det["monitored_branch_idx"] == mb and abs(det["overload"] - ov) < 1e-15

    # Verify period_major=True parity
    rep_pm = scr.screen_multi_period(
        ctgs, f_base.T, q_base=q_base.T, s_max_ctg=s_max, c_s=5000.0, dt=dt, top_m=24, period_major=True
    )
    np.testing.assert_allclose(rep_pm["penalty_cost"], rep["penalty_cost"], rtol=1e-13, atol=1e-13)
    assert rep_pm["top_violations"] == rep["top_violations"]

    # Verify cached SparseLodfMatrix (drop_tol=0.0) exact parity with streaming screener
    sp_mat = scr.build_sparse_lodf(ctgs, lodf_drop_tol=0.0, num_threads=4)
    sp_st = sp_mat.stats()
    assert sp_st["n_branches"] == g.ne and sp_st["n_contingencies"] == len(ctgs) and sp_st["nnz"] > 0
    rep_sp = sp_mat.screen_multi_period(
        f_base, q_base=q_base, s_max_ctg=s_max, c_s=5000.0, dt=dt, top_m=24, num_threads=4
    )
    np.testing.assert_allclose(rep_sp["penalty_cost"], rep["penalty_cost"], rtol=1e-11, atol=1e-11)
    assert abs(rep_sp["total_c3_penalty"] - rep["total_c3_penalty"]) / max(rep["total_c3_penalty"], 1.0) < 1e-11
    assert rep_sp["top_violations"] == rep["top_violations"]


def test_c3_multi_period_ots_primitives_and_closed_loop_polish(loaded_cases):
    g, bounds, demand = loaded_cases["14_ieee"]
    T = 4
    nb, ne = g.nb, g.ne
    pd0, qd0 = demand[:nb], demand[nb:]
    loads_t = np.zeros((T, nb, 2), dtype=np.float64)
    for t, mult in enumerate([0.92, 1.00, 1.08, 0.96]):
        loads_t[t, :, 0] = pd0 * mult
        loads_t[t, :, 1] = qd0 * mult

    batch = BatchOpfSolver(g, bounds)
    res = batch.solve_batch(loads_t, tol=1e-8)
    assert res["all_ok"]

    ends = np.column_stack((g.f_idx, g.t_idx))
    base_lines = np.column_stack(
        (g.Gff, g.Bff, g.Gft, g.Bft, g.Gtt, g.Btt, g.Gtf, g.Btf, np.where(g.has_rate_mask, g.rate_a_sq, np.inf))
    )

    # 1. compute_multi_period_sensitivities parity with per-period DiscreteControlHelper
    mp_sens = compute_multi_period_sensitivities(
        ends, base_lines, g.tap_ratio, res["bus"], res["thermal"], g.cost_scale, n_threads=4
    )
    disc = DiscreteControlHelper(g)
    for t in range(T):
        pt_t = batch.unpack_point(res, t)
        s_t = disc.sensitivities(pt_t)
        np.testing.assert_allclose(mp_sens["dj_dtap"][t], s_t["dj_dtap"], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(mp_sens["dj_dphi"][t], s_t["dj_dphi"], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(mp_sens["dj_dbs"][t], s_t["dj_dbs"], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(mp_sens["dj_dgs"][t], s_t["dj_dgs"], rtol=1e-13, atol=1e-13)

    # 2. assemble_multi_period_bus_shunts (including 2 shunts on the same bus)
    shunts = C3ShuntSpecs(
        bus=np.array([3, 3, 8, 13], dtype=np.uintp),
        gs_step=np.array([0.0005, 0.0002, 0.0, 0.0], dtype=np.float64),
        bs_step=np.array([0.05, 0.02, 0.04, 0.03], dtype=np.float64),
        step_lb=np.array([0, 0, -2, 0], dtype=np.int32),
        step_ub=np.array([4, 3, 4, 4], dtype=np.int32),
    )
    steps_t = np.zeros((T, 4), dtype=np.int32)
    steps_t[:, 0] = [1, 2, 0, 1]
    steps_t[:, 1] = [1, 0, 2, 1]
    base_sh = np.column_stack((g.gs_pu, g.bs_pu))
    asm = assemble_multi_period_bus_shunts(nb, shunts, steps_t, base_bus_shunts=base_sh, n_threads=2)
    assert asm.shape == (T, nb, 2)
    np.testing.assert_allclose(asm[0, 3, 0], g.gs_pu[3] + 0.0005 * 1 + 0.0002 * 1, atol=1e-15)
    np.testing.assert_allclose(asm[0, 3, 1], g.bs_pu[3] + 0.05 * 1 + 0.02 * 1, atol=1e-15)

    # 3. project_c3_shunts_from_q_mismatch (verify zero overshoot across 2 shunts on bus 3)
    qm = np.zeros((T, nb), dtype=np.float64)
    vm_b3 = res["bus"][0, 3, 0]
    # Exact target: 1 step of shunt 0 (0.05) + 1 step of shunt 1 (0.02) = 0.07 * vm^2
    qm[0, 3] = 0.07 * (vm_b3**2)
    proj = project_c3_shunts_from_q_mismatch(
        res["bus"], qm, shunts, np.zeros((T, 4), dtype=np.int32), q_mismatch_tol=1e-6, n_threads=2
    )
    assert proj["new_shunt_steps"][0, 0] == 1 and proj["new_shunt_steps"][0, 1] == 1
    assert proj["per_period_moved"][0] == 2 and proj["n_moved"] == 2

    # 4. recompute_multi_period_admittance_c3 parity with recompute_admittance_c3
    xfr_idx = np.array([7, 8, 9], dtype=np.uintp)
    z2 = g.r_pu[xfr_idx] ** 2 + g.x_pu[xfr_idx] ** 2
    g_sr = g.r_pu[xfr_idx] / z2
    b_sr = -g.x_pu[xfr_idx] / z2
    zeros3 = np.zeros(3, dtype=np.float64)
    rate_sq_x = np.where(g.has_rate_mask[xfr_idx], g.rate_a_sq[xfr_idx], np.inf)
    xfrs = C3TransformerSpecs(
        branch=xfr_idx,
        g_sr=g_sr,
        b_sr=b_sr,
        b_ch=g.b_pu[xfr_idx],
        g_fr=zeros3,
        b_fr=zeros3,
        g_to=zeros3,
        b_to=zeros3,
        rate_sq=rate_sq_x,
        tau_min=np.full(3, 0.90),
        tau_max=np.full(3, 1.10),
        tau_step=np.full(3, 0.00625),
        phi_min=np.full(3, -0.25),
        phi_max=np.full(3, 0.25),
        phi_step=np.zeros(3),  # continuous C3 phase shift
    )
    tau_t = np.tile(g.tap_ratio[xfr_idx], (T, 1))
    phi_t = np.tile(g.shift_rad[xfr_idx], (T, 1))
    tau_t[1, 0] = 1.025
    phi_t[2, 1] = 0.04
    act_t = np.ones((T, 3), dtype=np.uint8)
    act_t[3, 2] = 0  # offline transformer check
    lines_mp = recompute_multi_period_admittance_c3(base_lines, xfrs, tau_t, phi_t, xfr_active_t=act_t, n_threads=2)
    assert lines_mp.shape == (T, ne, 9)
    ref_t1 = recompute_admittance_c3(
        g_sr, b_sr, g.b_pu[xfr_idx], zeros3, zeros3, zeros3, zeros3, tau_t[1], phi_t[1], rate_sq_x
    )
    np.testing.assert_allclose(lines_mp[1, xfr_idx], ref_t1, rtol=1e-13, atol=1e-13)
    assert np.all(lines_mp[3, xfr_idx[2], :8] == 0.0)

    # 5. rank_multi_period_c3_moves + select_c3_greedy_batch_steps + real AC-OPF cost reduction
    cfg = C3DiscreteControlConfig(
        min_predicted_gain=1e-3,
        max_shunt_step_delta=1,
        cont_phi_step=0.02,
        max_tap_lattice_steps=1,
        top_k_per_period=4,
        max_shunts_per_bus=1,
        enable_shunts=True,
        enable_taps=True,
        enable_phases=True,
        n_threads=2,
    )
    steps_init = np.zeros((T, 4), dtype=np.int32)
    tau_init = np.tile(g.tap_ratio[xfr_idx], (T, 1))
    phi_init = np.tile(g.shift_rad[xfr_idx], (T, 1))

    ranked = rank_multi_period_c3_moves(
        ends, base_lines, res["bus"], res["thermal"], g.cost_scale,
        shunts=shunts, shunt_steps_t=steps_init,
        transformers=xfrs, xfr_tau_t=tau_init, xfr_phi_t=phi_init,
        config=cfg,
    )
    assert ranked.size > 0
    assert np.all(ranked["predicted_delta_cost"] < 0.0)
    assert np.all(np.diff(ranked["predicted_delta_cost"]) >= -1e-12)
    assert set(int(k) for k in ranked["kind"]).issubset({C3_CONTROL_SHUNT, C3_CONTROL_TAP, C3_CONTROL_PHASE})

    prop = select_c3_greedy_batch_steps(
        ends, base_lines, res["bus"], res["thermal"], g.cost_scale,
        shunts=shunts, shunt_steps_t=steps_init,
        transformers=xfrs, xfr_tau_t=tau_init, xfr_phi_t=phi_init,
        config=cfg,
    )
    assert prop["total_predicted_delta_cost"] < 0.0
    assert prop["n_shunt_moves"] + prop["n_tap_moves"] + prop["n_phase_moves"] == len(prop["applied_moves"])
    assert len(prop["applied_moves"]) > 0
    # Verify per-bus guardrail max_shunts_per_bus=1 on bus 3 (shunts 0 and 1 cannot BOTH move in the same period)
    for t in range(T):
        moved_b3 = int(prop["new_shunt_steps"][t, 0] != 0) + int(prop["new_shunt_steps"][t, 1] != 0)
        assert moved_b3 <= 1

    # Apply proposed moves to BatchOpfSolver and verify real AC-OPF total cost decreases!
    new_sh = assemble_multi_period_bus_shunts(nb, shunts, prop["new_shunt_steps"], base_bus_shunts=base_sh)
    new_ln = recompute_multi_period_admittance_c3(base_lines, xfrs, prop["new_xfr_tau"], prop["new_xfr_phi"])
    res_after = batch.solve_batch(loads_t, bus_shunts=new_sh, lines=new_ln, tol=1e-8)
    assert res_after["all_ok"]

    def _batch_gen_cost(r):
        tot = 0.0
        for t in range(T):
            pg = r["gen"][t, :, 0]
            tot += float(np.sum((g.c2 * pg + g.c1) * pg + g.c0))
        return tot

    cost_before = _batch_gen_cost(res)
    cost_after = _batch_gen_cost(res_after)
    assert cost_after < cost_before, f"Expected real AC-OPF cost reduction: {cost_before:.2f} -> {cost_after:.2f}"
