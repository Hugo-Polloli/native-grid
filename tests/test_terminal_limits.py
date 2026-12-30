# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Exact two-terminal current checks against the lossless two-bus solution."""

from dataclasses import replace

import numpy as np
import pytest

from native_grid.api import Grid, OpfSolver, ThermalTcrpConfig, audit_ac_opf


def transfer():
    # Cheap generation at bus 0 serves a 110 MW load at bus 1. Both
    # generators can provide the reactive power required at their end.
    grid = Grid.from_pi(
        name="transfer",
        base_mva=100.0,
        slack=0,
        shunt=[0, 0],
        vm=[[0.8, 1.1], [0.8, 1.1]],
        generator_bus=[0, 1],
        pg=[[0, 2], [0, 2]],
        qg=[[-2, 2], [-2, 2]],
        costs=[[0.03, 0.5, 0], [1, 4, 0]],
        fr=[0],
        to=[1],
        impedance=[0.08j],
        y_fr=[0],
        y_to=[0],
        tap=[1],
        shift=[0],
        rate=[0.72],
    )
    return grid, np.array([0, 1.1, 0, 0]), np.array([[-np.pi, np.pi]])


@pytest.mark.parametrize("side", [0, 1])
def test_one_sided_current_limit_reaches_exact_transfer_without_a_voltage_floor(side):
    g, demand, bounds = transfer()
    limits = np.zeros((1, 4))
    limits[0, 2 * side + 1] = 0.9**2
    conservative = OpfSolver(g, bounds).solve(demand, tol=1e-8)
    assert conservative["ok"] and conservative["point"].x[4] <= 0.72000001
    solver = OpfSolver(g, bounds, terminal_limits=limits)
    result = solver.solve(demand, tol=1e-8)
    assert result["ok"]
    p = result["point"]
    # For |I|=L, the voltage phasors differ by jXL. Their component
    # parallel to I is at most sqrt(Vmax²-(XL/2)²), attained at both maxima.
    exact = 0.9 * np.sqrt(1.1**2 - (0.08 * 0.9 / 2) ** 2)
    assert p.x[4] == pytest.approx(exact, abs=1e-7)
    assert p.x[5] == pytest.approx(1.1 - exact, abs=1e-7)
    voltage = p.x[:2] * np.exp(1j * p.x[2:4])
    assert abs((voltage[0] - voltage[1]) / 0.08j) == pytest.approx(0.9, abs=1e-7)
    assert p.lam_g[4 + side] > 1e-3 and p.lam_g[5 - side] == 0.0
    check = audit_ac_opf(g, p, demand, bounds, terminal_limits=limits, tol=1e-7)
    assert check["ok"] and check["kkt"] < 1e-7
    assert not audit_ac_opf(g, p, demand, bounds)["ok"]
    changed = replace(p, lam_g=p.lam_g.copy())
    changed.lam_g[5 - side] = 0.1
    assert not audit_ac_opf(g, changed, demand, bounds, terminal_limits=limits)["ok"]
    retried = solver.solve(demand, tol=1e-8, warm_start=changed)
    assert retried["ok"] and retried["point"].lam_g[5 - side] == 0.0
    assert retried["point"].x[4] == pytest.approx(exact, abs=1e-7)
    # Preserve the value at this voltage while changing the derivative.
    # A purely primal audit cannot identify the missing voltage derivative.
    slope_free = np.zeros_like(limits)
    slope_free[0, 2 * side] = (0.9 * p.x[side]) ** 2
    assert not audit_ac_opf(g, p, demand, bounds, terminal_limits=slope_free)["ok"]


def test_antiparallel_lossy_lines_preserve_a_binding_mixed_receiving_terminal():
    z = 0.01 + 0.08j
    # Lines 1 and 2 have opposite orientation. Only terminal 2 of line
    # 1 is tight. A radial third bus makes branch sorting observable.
    grid = Grid.from_pi(
        name="parallel",
        base_mva=100.0,
        slack=0,
        shunt=[0, 0, 0],
        vm=[[0.8, 1.1], [0.8, 1.1], [0.8, 1.2]],
        generator_bus=[0, 1],
        pg=[[0, 2], [0, 2]],
        qg=[[-2, 2], [-2, 2]],
        costs=[[0.03, 0.5, 0.0], [1, 4, 0.0]],
        fr=[2, 1, 0],
        to=[0, 0, 1],
        impedance=[0.1j, z, z],
        y_fr=[0, 0, 0],
        y_to=[0, 0, 0],
        tap=[1, 1, 1],
        shift=[0, 0, 0],
        rate=[1.0, 0.4, 0.8],
    )
    limits = np.array([[1.4, 0, 0, 0], [0, 0, 0.10, 0.14], [0, 1.3, 1.6, 0]])
    demand = np.array([0, 1.4, 0.05, 0, 0, 0])
    bounds = np.tile([-np.pi, np.pi], (3, 1))
    solver = OpfSolver(grid, bounds, terminal_limits=limits)
    result = solver.solve(demand, tol=1e-8)
    assert result["ok"]
    p = result["point"]
    assert audit_ac_opf(grid, p, demand, bounds, terminal_limits=limits, tol=1e-7)["ok"]
    mu = p.lam_g[6:].reshape(2, 3)
    assert mu[0, 1] == mu[1, 0] == 0 and mu[1, 1] > 1e-3
    v = p.x[:3] * np.exp(1j * p.x[3:6])
    source = v[0] * np.conj((v[0] - v[1]) / z)
    assert abs(source) ** 2 == pytest.approx(0.10 + 0.14 * abs(v[0]) ** 2, abs=1e-7)
    assert p.x[6] + p.x[7] - 1.45 == pytest.approx(2 * z.real * abs((v[0] - v[1]) / z) ** 2, abs=1e-7)
    swapped = limits.copy()
    swapped[1] = limits[1, [2, 3, 0, 1]]
    assert not audit_ac_opf(grid, p, demand, bounds, terminal_limits=swapped)["ok"]


def test_replacing_limits_rejects_bad_dimensions_and_stale_voltage_intervals():
    g, d, b = transfer()
    for data in ([[1, 2]], [[0, 0, 0, 0]], [[0, -1, 0, 0]], [[1, np.inf, 0, 1]], [[0, 1, np.nan, 0]]):
        with pytest.raises(ValueError):
            OpfSolver(g, b, terminal_limits=data)
    ratings = np.array([[0.7, 0.1, 0.9, 0.0]])
    with pytest.raises(ValueError, match="hard AC"):
        OpfSolver(g, b, terminal_limits=ratings, thermal_tcrp=ThermalTcrpConfig())
    solver = OpfSolver(g, b, terminal_limits=ratings)
    with pytest.raises(ValueError, match="voltage interval"):
        solver.update_buses(vm_max=np.full(2, 1.11))
    with pytest.raises(ValueError, match="line data"):
        solver.update_lines(np.ones((1, 9)))
    with pytest.raises(ValueError, match="hard AC"):
        solver.set_thermal_tcrp(ThermalTcrpConfig())
    assert solver.thermal_tcrp is None
    np.testing.assert_array_equal(solver.grid.vm_max, g.vm_max)
    original = ratings.copy()
    ratings.fill(0.001)
    result = solver.solve(d, tol=1e-8)
    assert result["ok"]
    p = result["point"]
    assert audit_ac_opf(g, p, d, b, terminal_limits=original)["ok"]
    assert not audit_ac_opf(g, p, d, b, terminal_limits=ratings)["ok"]
    with pytest.raises(ValueError, match="four real"):
        audit_ac_opf(g, p, d, b, terminal_limits=ratings[:, :-1])


def test_shunt_updates_preserve_the_asymmetric_limit_and_symbolic_plan():
    g, d, b = transfer()
    limits = np.array([[0, 0.9**2, 0, 0]])
    solver = OpfSolver(g, b, terminal_limits=limits)
    plan = solver.symbolic_plan_id()
    for update in ("shunts", "buses"):
        if update == "shunts":
            solver.update_bus_shunts([0.01, 0], [0, 0.02])
        else:
            solver.update_buses(gs_pu=np.zeros(2), bs_pu=np.zeros(2))
        assert solver.symbolic_plan_id() == plan
        r = solver.solve(d, tol=1.0e-8)
        assert r["ok"]
        p = r["point"]
        voltage = p.x[:2] * np.exp(1j * p.x[2:4])
        assert abs((voltage[0] - voltage[1]) / 0.08j) == pytest.approx(0.9, abs=1.0e-7)
        assert p.lam_g[4] > 1e-3 and p.lam_g[5] == 0
        assert audit_ac_opf(solver.grid, p, d, b, terminal_limits=limits)["ok"]


def test_parallel_branch_assembly_and_corrector_match_the_serial_solution():
    # 1,201 two-bus systems linked by a chain of unrated ties. The 12,009
    # branches exercise both parallel assembly and predictor/corrector updates.
    n = 1201
    src = np.arange(n) * 2
    from_bus = np.repeat(src, 9)
    to_bus = from_bus + 1
    reverse = np.tile(np.arange(9) % 2 == 1, n)
    f = np.r_[np.where(reverse, to_bus, from_bus), src[1:]]
    t = np.r_[np.where(reverse, from_bus, to_bus), src[:-1]]
    # Nine equal circuits per pair. Only one binding terminal, alternating
    # between from and to. Random input order decouples IDs from internal sort.
    limits = np.zeros((len(f), 4))
    limits[: 9 * n, 0] = 1.0
    limits[: 9 * n, 2] = 1.5
    k = np.arange(n)
    rated = 9 * k + k % 9
    limits[rated] = 0
    limits[rated, 1 + 2 * reverse[rated].astype(int)] = (0.9 / 9) ** 2
    perm = np.random.default_rng(20261230).permutation(len(f))
    limits = limits[perm]
    g = Grid.from_pi(
        name="coupled pairs",
        base_mva=100.0,
        slack=0,
        shunt=np.zeros(2 * n),
        vm=np.tile([0.8, 1.1], (2 * n, 1)),
        generator_bus=np.arange(2 * n),
        pg=np.tile([0.0, 2.0], (2 * n, 1)),
        qg=np.tile([-2.0, 2.0], (2 * n, 1)),
        costs=np.tile([[0.03, 0.5, 0.0], [1, 4, 0.0]], (n, 1)),
        fr=f[perm],
        to=t[perm],
        impedance=np.r_[np.full(9 * n, 0.08j * 9), np.full(n - 1, 0.1j)][perm],
        y_fr=np.zeros(len(f)),
        y_to=np.zeros(len(f)),
        tap=np.ones(len(f)),
        shift=np.zeros(len(f)),
        rate=np.r_[np.full(9 * n, 0.72 / 9), np.zeros(n - 1)][perm],
    )
    d = np.r_[np.tile([0.0, 1.1], n), np.zeros(2 * n)]
    b = np.tile([-np.pi, np.pi], (g.ne, 1))
    results = []
    for threads in (1, 2):
        s = OpfSolver(g, b, terminal_limits=limits)
        s.set_internal_threads(threads)
        result = s.solve(d, tol=1.0e-9)
        assert result["ok"]
        q = result["point"]
        assert audit_ac_opf(g, q, d, b, tol=1.0e-7, terminal_limits=limits)["ok"]
        # The receiving bus has no ties, so net load measures actual transfer.
        received = 1.1 - q.x[4 * n + 1 : 6 * n : 2]
        predicted = 0.9 * np.sqrt(1.1**2 - (0.9 * 0.08 / 2) ** 2)
        np.testing.assert_allclose(received, predicted, rtol=0, atol=1.0e-6)
        inactive = np.all(limits[g.has_rate_mask].reshape(-1, 2, 2) == 0, axis=2)
        prices = q.lam_g[4 * n :].reshape(2, -1).T
        assert np.all(prices[inactive] == 0) and np.count_nonzero(prices > 1e-3) == n
        results.append(np.r_[q.x, q.lam_x, q.lam_g, q.angle])
    np.testing.assert_allclose(*results, atol=1.0e-7, rtol=1.0e-7)
