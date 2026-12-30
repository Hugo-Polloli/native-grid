# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""High-level zero-copy NumPy Python API for all 5 `native-grid` 2.0 Rust engines:
  1. Single-period AC-OPF (hard & 2-tier elastic TCRP) + independent float64 KKT auditor
  2. Zero-rebuild Batched SIMD N-1 contingency engine (Scalar / SIMD-4 / SIMD-8 / Auto)
  3. Exact coupled Block-Arrowhead Schur preventive/corrective AC-SCOPF
  4. Pure-Rust zero-cancellation SPD `MP-BlockTridiag` multi-period AC-OPF + BESS
  5. Pure-Rust Tarjan bridge filter, O(|E|) AC KKT dual switching sensitivity, SC-OTS & discrete controls
"""

from __future__ import annotations

import ctypes as ct
import math
import weakref
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Literal, Sequence

import numpy as np

from .ffi import (
    C3_MOVE_CANDIDATE_DTYPE,
    C3_SHUNT_SPEC_DTYPE,
    C3_XFR_SPEC_DTYPE,
    LODF_VIOLATION_DTYPE,
    NG_FEAT_AC_PI_REFINEMENT,
    NG_FEAT_TERMINAL_LIMITS,
    NgBatchOpfSolveArgs,
    NgC3DiscreteConfig,
    NgC3GreedySummary,
    NgLodfScreenArgs,
    NgLodfScreenSummary,
    get_library,
)


def _wrap_shift_rad(shift: np.ndarray) -> np.ndarray:
    s = np.asarray(shift, dtype=np.float64)
    return np.ascontiguousarray(np.pi - np.mod(np.pi - s, 2.0 * np.pi), dtype=np.float64)


def _fb(u: np.ndarray, v: np.ndarray) -> float:
    if u.size == 0:
        return 0.0
    au, av = np.abs(u), np.abs(v)
    big = np.maximum(au, av)
    small = np.minimum(au, av)
    corr = small * (small / np.where(big == 0.0, 1.0, np.hypot(u, v) + big))
    rem = np.where(au >= av, v + 2.0 * np.minimum(u, 0.0), u + 2.0 * np.minimum(v, 0.0))
    return float(np.max(np.abs(rem - corr), initial=0.0))


def _err(a: np.ndarray) -> float:
    return float(np.max(a, initial=0.0))


# ============================================================================
# Data Structures & MATPOWER v2 Loader
# ============================================================================


@dataclass
class Grid:
    """Normalized AC power-grid model in per-unit MATPOWER conventions."""

    name: str
    nb: int
    ng: int
    ne: int
    base_mva: float
    cost_scale: float
    slack_idx: np.ndarray
    non_slack_mask: np.ndarray
    gen_bus_idx: np.ndarray
    f_idx: np.ndarray
    t_idx: np.ndarray
    r_pu: np.ndarray
    x_pu: np.ndarray
    b_pu: np.ndarray
    tap_ratio: np.ndarray
    shift_rad: np.ndarray
    rate_a: np.ndarray
    rate_a_sq: np.ndarray
    has_rate_mask: np.ndarray
    gs_pu: np.ndarray
    bs_pu: np.ndarray
    vm_min: np.ndarray
    vm_max: np.ndarray
    pg_min: np.ndarray
    pg_max: np.ndarray
    qg_min: np.ndarray
    qg_max: np.ndarray
    free_pg_mask: np.ndarray
    free_qg_mask: np.ndarray
    c2: np.ndarray
    c1: np.ndarray
    c0: np.ndarray
    Gff: np.ndarray
    Bff: np.ndarray
    Gft: np.ndarray
    Bft: np.ndarray
    Gtf: np.ndarray
    Btf: np.ndarray
    Gtt: np.ndarray
    Btt: np.ndarray

    @classmethod
    def from_pi(
        cls, *, name, base_mva, slack, shunt, vm, generator_bus, pg, qg, costs,
        fr, to, impedance, y_fr, y_to, tap, shift, rate,
    ) -> "Grid":
        """Build a connected per-unit network with independent terminal shunts.

        The from shunt lies inside the ideal tap. The other shunt is at
        the to terminal. Voltages and generator limits are (min, max)
        columns. Polynomial coefficients are in descending order in pu power.
        """
        def column(values, shape, dtype=np.float64):
            arr = np.asarray(values)
            if arr.shape != shape:
                raise ValueError(f"expected array of shape {shape}, got {arr.shape}")
            if dtype is np.int64 and arr.dtype.kind not in "iu":
                raise ValueError("bus indices must be integers")
            if dtype is np.float64 and np.iscomplexobj(arr):
                raise ValueError("real-valued network data required")
            return np.array(arr, dtype=dtype, order="C", copy=True)

        nb, ng, ne = np.size(shunt), np.size(generator_bus), np.size(fr)
        if (isinstance(base_mva, bool) or not isinstance(base_mva, (int, float, np.integer, np.floating))
                or not 0. < base_mva <= np.finfo(np.float64).max
                or not isinstance(slack, (int, np.integer)) or isinstance(slack, bool)
                or not 0 <= slack < nb or ne == 0 or ng == 0):
            raise ValueError("invalid base, reference or empty AC network")
        base_mva = float(base_mva)
        shunt = column(shunt, (nb,), np.complex128)
        vm = column(vm, (nb, 2))
        generator_bus = column(generator_bus, (ng,), np.int64)
        pg, qg = (column(a, (ng, 2)) for a in (pg, qg))
        costs = column(costs, (ng, 3))
        fr, to = (column(a, (ne,), np.int64) for a in (fr, to))
        impedance, y_fr, y_to = (column(a, (ne,), np.complex128) for a in (impedance, y_fr, y_to))
        tap, shift, rate = (column(a, (ne,)) for a in (tap, shift, rate))
        if any(np.any(a < 0) or np.any(a >= nb) for a in (fr, to, generator_bus)):
            raise ValueError("invalid internal bus index")
        if np.any(fr == to) or connected_components(nb, fr, to) != 1:
            raise ValueError("self-loop or disconnected active network")
        if np.any(impedance == 0.) or np.any(tap <= 0.) or np.any(rate < 0.):
            raise ValueError("invalid series impedance, tap or thermal rating")
        if np.any(vm[:, 0] <= 0.) or any(np.any(a[:, 0] > a[:, 1]) for a in (vm, pg, qg)):
            raise ValueError("invalid voltage or generator limits")
        if np.any(costs[:, 0] < 0.):
            raise ValueError("nonconvex generator cost")
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            y = 1. / impedance
            tr = tap * np.exp(1j * shift)
            tap_sq = tap**2
            ff, ft, tf, tt = (y + y_fr) / tap_sq, -y / tr.conj(), -y / tr, y + y_to
            rate_sq = rate**2
            spans = [a[:, 1] - a[:, 0] for a in (vm, pg, qg)]
        if np.any((rate > 0.) & (rate_sq == 0.)):
            raise ValueError("thermal rating underflow")
        if not all(np.isfinite(a).all() for a in (
            shunt, vm, pg, qg, costs, impedance, y_fr, y_to, tap, tap_sq, shift, rate_sq, ff, ft, tf, tt, *spans,
        )):
            raise ValueError("nonfinite normalized network data")
        free = pg[:, 1] > pg[:, 0]
        scale = max(float(np.abs(costs[free, :2]).max(initial=0.)), 1.0)
        return cls(
            name=name, nb=nb, ng=len(pg), ne=len(fr), base_mva=base_mva, cost_scale=scale,
            slack_idx=np.array([slack]), non_slack_mask=np.arange(nb) != slack,
            gen_bus_idx=generator_bus, f_idx=fr, t_idx=to,
            r_pu=impedance.real.copy(), x_pu=impedance.imag.copy(), b_pu=(y_fr + y_to).imag.copy(),
            tap_ratio=tap, shift_rad=shift, rate_a=rate, rate_a_sq=rate_sq, has_rate_mask=rate > 0.,
            gs_pu=shunt.real.copy(), bs_pu=shunt.imag.copy(), vm_min=vm[:, 0].copy(), vm_max=vm[:, 1].copy(),
            pg_min=pg[:, 0].copy(), pg_max=pg[:, 1].copy(), qg_min=qg[:, 0].copy(), qg_max=qg[:, 1].copy(),
            free_pg_mask=free, free_qg_mask=qg[:, 1] > qg[:, 0],
            c2=costs[:, 0].copy(), c1=costs[:, 1].copy(), c0=costs[:, 2].copy(),
            Gff=ff.real.copy(), Bff=ff.imag.copy(), Gft=ft.real.copy(), Bft=ft.imag.copy(),
            Gtf=tf.real.copy(), Btf=tf.imag.copy(), Gtt=tt.real.copy(), Btt=tt.imag.copy(),
        )

    def copy(self) -> "Grid":
        return Grid(
            name=self.name,
            nb=self.nb,
            ng=self.ng,
            ne=self.ne,
            base_mva=self.base_mva,
            cost_scale=self.cost_scale,
            slack_idx=self.slack_idx.copy(),
            non_slack_mask=self.non_slack_mask.copy(),
            gen_bus_idx=self.gen_bus_idx.copy(),
            f_idx=self.f_idx.copy(),
            t_idx=self.t_idx.copy(),
            r_pu=self.r_pu.copy(),
            x_pu=self.x_pu.copy(),
            b_pu=self.b_pu.copy(),
            tap_ratio=self.tap_ratio.copy(),
            shift_rad=self.shift_rad.copy(),
            rate_a=self.rate_a.copy(),
            rate_a_sq=self.rate_a_sq.copy(),
            has_rate_mask=self.has_rate_mask.copy(),
            gs_pu=self.gs_pu.copy(),
            bs_pu=self.bs_pu.copy(),
            vm_min=self.vm_min.copy(),
            vm_max=self.vm_max.copy(),
            pg_min=self.pg_min.copy(),
            pg_max=self.pg_max.copy(),
            qg_min=self.qg_min.copy(),
            qg_max=self.qg_max.copy(),
            free_pg_mask=self.free_pg_mask.copy(),
            free_qg_mask=self.free_qg_mask.copy(),
            c2=self.c2.copy(),
            c1=self.c1.copy(),
            c0=self.c0.copy(),
            Gff=self.Gff.copy(),
            Bff=self.Bff.copy(),
            Gft=self.Gft.copy(),
            Bft=self.Bft.copy(),
            Gtf=self.Gtf.copy(),
            Btf=self.Btf.copy(),
            Gtt=self.Gtt.copy(),
            Btt=self.Btt.copy(),
        )


@dataclass
class OpfPoint:
    """Primal-dual AC-OPF operating point."""

    x: np.ndarray
    lam_g: np.ndarray
    lam_x: np.ndarray
    angle: np.ndarray

    @classmethod
    def _from_solver_tables(cls, bus, gen, thermal, rated, angle):
        """Collect terminal multipliers in from-end order, then to-end order."""
        vm, va, lp, lq, mv, ma = bus.T
        pg, qg, mp, mq = gen.T
        return cls(
            x=np.concatenate((vm, va, pg, qg)),
            lam_g=np.concatenate((lp, lq, thermal[rated].T.reshape(-1))),
            lam_x=np.concatenate((mv, ma, mp, mq)),
            angle=angle.copy(),
        )

    @staticmethod
    def vector_lengths(grid: Grid) -> dict[str, int]:
        """Dimensions of primal, box, power/thermal and angle vectors."""
        nx = 2 * (grid.nb + grid.ng)
        return {
            "x": nx,
            "lam_x": nx,
            "lam_g": 2 * (grid.nb + int(grid.has_rate_mask.sum())),
            "angle": grid.ne,
        }


@dataclass(frozen=True)
class ThermalTcrpConfig:
    """2-tier convex piecewise-linear thermal overload penalty (ARPA-E GO C2 TCRP)."""

    tier1_width: float = 50.0
    tier1_slope_per_mva: float = 5000.0
    tier2_slope_per_mva: float = 50000.0
    tier1_width_mode: Literal["mva", "pu", "relative"] = "mva"
    enabled: bool = True

    def branch_w1_pu(self, grid: Grid) -> np.ndarray:
        if self.tier1_width_mode == "mva":
            return np.full(grid.ne, float(self.tier1_width) / float(grid.base_mva), dtype=np.float64)
        if self.tier1_width_mode == "pu":
            return np.full(grid.ne, float(self.tier1_width), dtype=np.float64)
        return np.asarray(grid.rate_a, dtype=np.float64) * float(self.tier1_width)

    def to_solver_array(self, grid: Grid) -> np.ndarray:
        out = np.empty((grid.ne, 3), dtype=np.float64)
        if not self.enabled:
            out[:, 0] = 0.0
            out[:, 1] = np.inf
            out[:, 2] = np.inf
            return out
        scale = float(grid.base_mva) / float(grid.cost_scale)
        c1_s = float(self.tier1_slope_per_mva) * scale
        c2_s = float(self.tier2_slope_per_mva) * scale
        w1 = self.branch_w1_pu(grid)
        rated = np.asarray(grid.has_rate_mask, dtype=bool)
        out[:, 0] = np.where(rated, w1, 0.0)
        out[:, 1] = np.where(rated, c1_s, np.inf)
        out[:, 2] = np.where(rated, c2_s, np.inf)
        return np.ascontiguousarray(out, dtype=np.float64)


@dataclass(frozen=True)
class VoltageTcrpConfig:
    """2-tier convex piecewise-linear bus voltage slack penalty."""

    tier1_width_pu: float = 0.02
    tier1_slope_per_pu: float = 500000.0
    tier2_slope_per_pu: float = 5000000.0
    enabled: bool = False

    def to_solver_array(self, grid: Grid) -> np.ndarray:
        out = np.empty((grid.nb, 3), dtype=np.float64)
        if not self.enabled:
            out[:, 0] = 0.0
            out[:, 1] = np.inf
            out[:, 2] = np.inf
            return out
        c1_s = float(self.tier1_slope_per_pu) / float(grid.cost_scale)
        c2_s = float(self.tier2_slope_per_pu) / float(grid.cost_scale)
        out[:, 0] = float(self.tier1_width_pu)
        out[:, 1] = c1_s
        out[:, 2] = c2_s
        return np.ascontiguousarray(out, dtype=np.float64)


@dataclass(frozen=True)
class BusPqTcrpConfig:
    """2-tier (or 1-tier C3 L1 when width=0) convex elastic bus P/Q mismatch penalty."""

    p_tier1_width_pu: float = 0.0
    p_tier1_slope_per_pu: float = 1e6
    p_tier2_slope_per_pu: float = 1e6
    q_tier1_width_pu: float = 0.0
    q_tier1_slope_per_pu: float = 1e6
    q_tier2_slope_per_pu: float = 1e6
    p_enabled: bool = True
    q_enabled: bool = True
    enabled: bool = True

    @classmethod
    def from_c3(cls, c_p: float, c_q: float, dt: float = 1.0) -> "BusPqTcrpConfig":
        """Exact ARPA-E C3 L1 bus mismatch penalties `c_p * dt * |p_mis| + c_q * dt * |q_mis|`."""
        cp = float(c_p) * float(dt)
        cq = float(c_q) * float(dt)
        return cls(
            p_tier1_width_pu=0.0,
            p_tier1_slope_per_pu=cp,
            p_tier2_slope_per_pu=cp,
            q_tier1_width_pu=0.0,
            q_tier1_slope_per_pu=cq,
            q_tier2_slope_per_pu=cq,
            p_enabled=math.isfinite(cp) and cp > 0.0,
            q_enabled=math.isfinite(cq) and cq > 0.0,
            enabled=True,
        )

    def to_solver_array(self, grid: Grid, *, scale_mult: float = 1.0) -> np.ndarray:
        """Return contiguous `(nb, 6)` float64 `[w_p1, c_p1, c_p2, w_q1, c_q1, c_q2]` in original bus order."""
        out = np.empty((grid.nb, 6), dtype=np.float64)
        inv_cs = float(scale_mult) / float(grid.cost_scale)
        if not self.enabled or not self.p_enabled:
            out[:, 0] = 0.0
            out[:, 1] = np.inf
            out[:, 2] = np.inf
        else:
            out[:, 0] = float(self.p_tier1_width_pu)
            out[:, 1] = float(self.p_tier1_slope_per_pu) * inv_cs
            out[:, 2] = float(self.p_tier2_slope_per_pu) * inv_cs
        if not self.enabled or not self.q_enabled:
            out[:, 3] = 0.0
            out[:, 4] = np.inf
            out[:, 5] = np.inf
        else:
            out[:, 3] = float(self.q_tier1_width_pu)
            out[:, 4] = float(self.q_tier1_slope_per_pu) * inv_cs
            out[:, 5] = float(self.q_tier2_slope_per_pu) * inv_cs
        return np.ascontiguousarray(out, dtype=np.float64)

    def to_mp_solver_array(self, grid: Grid, dt_t: np.ndarray) -> np.ndarray:
        """Return contiguous `(T, nb, 6)` float64 scaled by `dt_t[t] / grid.cost_scale`."""
        dt_arr = np.asarray(dt_t, dtype=np.float64)
        T = int(dt_arr.size)
        out = np.empty((T, grid.nb, 6), dtype=np.float64)
        for t in range(T):
            out[t] = self.to_solver_array(grid, scale_mult=float(dt_arr[t]))
        return np.ascontiguousarray(out, dtype=np.float64)


@dataclass
class HvdcConfig:
    """Native HVDC links specification (lossless C3 or lossy + converter MVA circle).

    Sign convention (matching ARPA-E C3 `c3_spec.py` & AC branch flows):
      `p_fr`, `q_fr` withdrawn from `f_idx`; `p_to`, `q_to` withdrawn from `t_idx`.
    """

    f_idx: np.ndarray
    t_idx: np.ndarray
    p_min: np.ndarray
    p_max: np.ndarray
    q_fr_min: np.ndarray
    q_fr_max: np.ndarray
    q_to_min: np.ndarray
    q_to_max: np.ndarray
    loss0: np.ndarray | None = None
    loss1: np.ndarray | None = None
    s_fr_max: np.ndarray | None = None
    s_to_max: np.ndarray | None = None
    c1: np.ndarray | None = None
    c2: np.ndarray | None = None

    @property
    def n_dc(self) -> int:
        return int(len(self.f_idx))

    @classmethod
    def from_c3(
        cls,
        f_idx: np.ndarray | Sequence[int],
        t_idx: np.ndarray | Sequence[int],
        pdc_ub: np.ndarray | Sequence[float],
        q_fr_min: np.ndarray | Sequence[float],
        q_fr_max: np.ndarray | Sequence[float],
        q_to_min: np.ndarray | Sequence[float],
        q_to_max: np.ndarray | Sequence[float],
    ) -> "HvdcConfig":
        """Construct lossless ARPA-E C3 HVDC links (`p_dc in [-pdc_ub, +pdc_ub]`, zero losses/cost)."""
        pub = np.asarray(pdc_ub, dtype=np.float64)
        return cls(
            f_idx=np.asarray(f_idx, dtype=np.int64),
            t_idx=np.asarray(t_idx, dtype=np.int64),
            p_min=-pub.copy(),
            p_max=pub.copy(),
            q_fr_min=np.asarray(q_fr_min, dtype=np.float64),
            q_fr_max=np.asarray(q_fr_max, dtype=np.float64),
            q_to_min=np.asarray(q_to_min, dtype=np.float64),
            q_to_max=np.asarray(q_to_max, dtype=np.float64),
        )

    def to_solver_arrays(
        self,
        rank: np.ndarray | None,
        cost_scale: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pack `(dc_ends[n_dc, 2] uintp, dc_params[n_dc, 12] float64)` per Frozen Shared Contract."""
        n_dc = self.n_dc
        f = np.asarray(self.f_idx, dtype=np.int64)
        t = np.asarray(self.t_idx, dtype=np.int64)
        if rank is not None:
            f = rank[f]
            t = rank[t]
        ends = np.ascontiguousarray(np.column_stack((f, t)), dtype=np.uintp)
        cs = float(cost_scale)
        zeros = np.zeros(n_dc, dtype=np.float64)
        params = np.ascontiguousarray(
            np.column_stack(
                (
                    np.asarray(self.p_min, dtype=np.float64),
                    np.asarray(self.p_max, dtype=np.float64),
                    np.asarray(self.q_fr_min, dtype=np.float64),
                    np.asarray(self.q_fr_max, dtype=np.float64),
                    np.asarray(self.q_to_min, dtype=np.float64),
                    np.asarray(self.q_to_max, dtype=np.float64),
                    zeros if self.loss0 is None else np.asarray(self.loss0, dtype=np.float64),
                    zeros if self.loss1 is None else np.asarray(self.loss1, dtype=np.float64),
                    zeros if self.s_fr_max is None else np.asarray(self.s_fr_max, dtype=np.float64),
                    zeros if self.s_to_max is None else np.asarray(self.s_to_max, dtype=np.float64),
                    zeros if self.c1 is None else np.asarray(self.c1, dtype=np.float64) / cs,
                    zeros if self.c2 is None else np.asarray(self.c2, dtype=np.float64) / cs,
                )
            ),
            dtype=np.float64,
        )
        return ends, params

    def initial_state(self) -> np.ndarray:
        """Return interior midpoint `[n_dc, 6]` = `[p_dc, q_fr, q_to, 0, 0, 0]`."""
        n_dc = self.n_dc
        out = np.zeros((n_dc, 6), dtype=np.float64)
        if n_dc > 0:
            out[:, 0] = 0.5 * (np.asarray(self.p_min, dtype=np.float64) + np.asarray(self.p_max, dtype=np.float64))
            out[:, 1] = 0.5 * (np.asarray(self.q_fr_min, dtype=np.float64) + np.asarray(self.q_fr_max, dtype=np.float64))
            out[:, 2] = 0.5 * (np.asarray(self.q_to_min, dtype=np.float64) + np.asarray(self.q_to_max, dtype=np.float64))
        return np.ascontiguousarray(out, dtype=np.float64)


@dataclass(frozen=True)
class EnergyWindowConfig:
    """Multi-interval energy constraints/soft penalties (`sum_{t=t_start..=t_end} dt[t]*pg[t, g]`)."""

    gen_idx: np.ndarray
    t_start: np.ndarray
    t_end: np.ndarray
    e_min: np.ndarray
    e_max: np.ndarray
    c_e_lb: np.ndarray
    c_e_ub: np.ndarray

    @property
    def n_win(self) -> int:
        return int(len(self.gen_idx))

    def to_solver_arrays(self, cost_scale: float) -> tuple[np.ndarray, np.ndarray]:
        """Pack `(win_meta[n_win, 3] uintp, win_spec[n_win, 4] float64)` with penalties scaled by `1/cost_scale`."""
        meta = np.ascontiguousarray(
            np.column_stack(
                (
                    np.asarray(self.gen_idx, dtype=np.uintp),
                    np.asarray(self.t_start, dtype=np.uintp),
                    np.asarray(self.t_end, dtype=np.uintp),
                )
            ),
            dtype=np.uintp,
        )
        cs = float(cost_scale)
        c_lb = np.asarray(self.c_e_lb, dtype=np.float64)
        c_ub = np.asarray(self.c_e_ub, dtype=np.float64)
        spec = np.ascontiguousarray(
            np.column_stack(
                (
                    np.asarray(self.e_min, dtype=np.float64),
                    np.asarray(self.e_max, dtype=np.float64),
                    np.where(np.isfinite(c_lb), c_lb / cs, np.inf),
                    np.where(np.isfinite(c_ub), c_ub / cs, np.inf),
                )
            ),
            dtype=np.float64,
        )
        return meta, spec


def connected_components(nb: int, f_idx: np.ndarray, t_idx: np.ndarray) -> int:
    edges = np.ascontiguousarray(np.column_stack((f_idx, t_idx)), dtype=np.uintp)
    return int(get_library().ng_connected_components(int(nb), int(len(f_idx)), edges))


def find_bridges(
    nb: int,
    f_idx: np.ndarray,
    t_idx: np.ndarray,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Pure-Rust iterative Tarjan bridge finder (multi-edge safe)."""
    ne = int(len(f_idx))
    edges = np.ascontiguousarray(np.column_stack((f_idx, t_idx)), dtype=np.uintp)
    out = np.zeros(ne, dtype=np.uint8)
    mask_ptr = 0
    if active_mask is not None:
        m_arr = np.ascontiguousarray(active_mask, dtype=np.uint8)
        mask_ptr = m_arr.ctypes.data
    rc = int(get_library().ng_find_bridges(int(nb), ne, edges, mask_ptr, out))
    if rc != 0:
        raise RuntimeError(f"ng_find_bridges failed with rc={rc}")
    return out.astype(bool)


def load_matpower(path_or_bytes: Path | str | bytes) -> tuple[Grid, np.ndarray, np.ndarray]:
    """Load PGLib-OPF in MATPOWER v2 format with independent generator P/Q bounds.

    Use read_matpower() for MATPOWER-specific validation and external row mappings.
    """
    from .matpower import read_matpower

    case = read_matpower(path_or_bytes, formulation="pglib")
    return case.grid, case.bounds, case.demand


def _pack_raw_tables(grid: Grid, bounds: np.ndarray, demand: np.ndarray):
    nb = grid.nb
    ends = np.ascontiguousarray(np.column_stack((grid.f_idx, grid.t_idx)), dtype=np.uintp)
    amin = np.where(grid.non_slack_mask, -np.inf, 0.0)
    amax = np.where(grid.non_slack_mask, np.inf, 0.0)
    buses = np.ascontiguousarray(
        np.column_stack((grid.gs_pu, grid.bs_pu, grid.vm_min, grid.vm_max, amin, amax)),
        dtype=np.float64,
    )
    rate_sq = np.where(grid.has_rate_mask, grid.rate_a_sq, np.inf)
    lines = np.ascontiguousarray(
        np.column_stack(
            (grid.Gff, grid.Bff, grid.Gft, grid.Bft, grid.Gtt, grid.Btt, grid.Gtf, grid.Btf, rate_sq)
        ),
        dtype=np.float64,
    )
    ang_bounds = np.ascontiguousarray(bounds, dtype=np.float64)
    pg_min = np.asarray(grid.pg_min, dtype=np.float64)
    pg_max = np.where(grid.free_pg_mask, grid.pg_max, pg_min)
    qg_min = np.asarray(grid.qg_min, dtype=np.float64)
    qg_max = np.where(grid.free_qg_mask, grid.qg_max, qg_min)
    cs = float(grid.cost_scale)
    gens = np.ascontiguousarray(
        np.column_stack(
            (grid.gen_bus_idx.astype(np.float64), pg_min, pg_max, qg_min, qg_max, grid.c2 / cs, grid.c1 / cs)
        ),
        dtype=np.float64,
    )
    gens_raw = np.ascontiguousarray(
        np.column_stack(
            (grid.gen_bus_idx.astype(np.float64), pg_min, pg_max, qg_min, qg_max, grid.c2, grid.c1, grid.c0)
        ),
        dtype=np.float64,
    )
    load = np.ascontiguousarray(np.column_stack((demand[:nb], demand[nb:])), dtype=np.float64)
    return ends, buses, lines, ang_bounds, gens, gens_raw, load


# ============================================================================
# 1. Single-Period Continuous AC-OPF + 2-Tier Elastic TCRP + Rust KKT Audit
# ============================================================================


def _require_pi_refinement(lib) -> None:
    if not (
        lib.ng_abi_features() & NG_FEAT_AC_PI_REFINEMENT
        and hasattr(lib, "ng_opf_polish_hard")
        and hasattr(lib, "ng_opf_audit_pi")
    ):
        raise RuntimeError("rebuild native-grid with hard AC pi refinement support")


def _terminal_table(lib, grid, values):
    if not (
        lib.ng_abi_features() & NG_FEAT_TERMINAL_LIMITS
        and hasattr(lib, "ng_opfs_set_terminal_limits")
        and hasattr(lib, "ng_opf_audit_terminals")
    ):
        raise RuntimeError("rebuild native-grid with terminal rating support")
    data = np.asarray(values)
    if data.shape != (grid.ne, 4) or data.dtype.kind not in "iuf":
        raise ValueError("terminal limits require four real coefficients per branch")
    data = np.ascontiguousarray(data, dtype=np.float64)
    if not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("terminal limits must be finite and nonnegative")
    if not np.array_equal((data > 0).any(axis=1), grid.has_rate_mask):
        raise ValueError("terminal limits change the rated branch mask")
    return data


def _pack_hard_point(grid: Grid, point: OpfPoint, demand: np.ndarray, bounds: np.ndarray):
    n, m, ng = grid.nb, grid.ne, grid.ng
    for name, size in OpfPoint.vector_lengths(grid).items():
        if np.shape(getattr(point, name)) != (size,):
            raise ValueError(f"invalid AC point vector {name}")
    if np.shape(demand) != (2 * n,) or np.shape(bounds) != (m, 2):
        raise ValueError("invalid AC demand or angle bounds")
    ends, buses, lines, ang_bounds, _, gens_raw, load = _pack_raw_tables(grid, bounds, demand)
    if ends.shape != (m, 2) or lines.shape != (m, 9) or buses.shape != (n, 6) or gens_raw.shape != (ng, 8):
        raise ValueError("invalid AC equipment dimensions")

    vm, va, pg, qg = np.split(point.x, [n, 2 * n, 2 * n + ng])
    mv, ma, mp, mq = np.split(point.lam_x, [n, 2 * n, 2 * n + ng])
    lp, lq, mu = np.split(point.lam_g, [n, 2 * n])
    bus_sol = np.ascontiguousarray(np.column_stack((vm, va, lp, lq, mv, ma)), dtype=np.float64)
    gen_sol = np.ascontiguousarray(np.column_stack((pg, qg, mp, mq)), dtype=np.float64)
    th_sol = np.zeros((m, 2), dtype=np.float64)
    if int(grid.has_rate_mask.sum()) > 0:
        th_sol[grid.has_rate_mask] = mu.reshape(2, -1).T
    ang_dual = np.ascontiguousarray(point.angle, dtype=np.float64)
    return ends, buses, lines, ang_bounds, gens_raw, load, bus_sol, gen_sol, th_sol, ang_dual


def audit_ac_opf(
    grid: Grid,
    point: OpfPoint,
    demand: np.ndarray,
    bounds: np.ndarray,
    *,
    thermal_tcrp: ThermalTcrpConfig | None = None,
    thermal_slacks: np.ndarray | None = None,
    voltage_tcrp: VoltageTcrpConfig | None = None,
    voltage_slacks: np.ndarray | None = None,
    bus_pq_tcrp: BusPqTcrpConfig | None = None,
    bus_pq_slacks: np.ndarray | None = None,
    hvdc: HvdcConfig | None = None,
    hvdc_sol: np.ndarray | None = None,
    hvdc_aux: np.ndarray | None = None,
    tol: float = 1e-5,
    terminal_limits: np.ndarray | None = None,
    _pi: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run the independent pure-Rust float64 complex-polar KKT, TCRP, bus-PQ & HVDC auditor."""
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be positive and finite")
    lib = get_library()
    n, m, ng = grid.nb, grid.ne, grid.ng
    ends, buses, lines, ang_bounds, gens_raw, load, bus_sol, gen_sol, th_sol, ang_dual = (
        _pack_hard_point(grid, point, demand, bounds)
    )

    th_cfg = (
        thermal_tcrp.to_solver_array(grid)
        if (thermal_tcrp is not None and thermal_tcrp.enabled)
        else None
    )
    v_cfg = (
        voltage_tcrp.to_solver_array(grid)
        if (voltage_tcrp is not None and voltage_tcrp.enabled)
        else None
    )
    th_sl = np.ascontiguousarray(thermal_slacks, dtype=np.float64) if thermal_slacks is not None else None
    v_sl = np.ascontiguousarray(voltage_slacks, dtype=np.float64) if voltage_slacks is not None else None

    pq_cfg = bus_pq_tcrp.to_solver_array(grid) if (bus_pq_tcrp is not None and bus_pq_tcrp.enabled) else None
    pq_sl = np.ascontiguousarray(bus_pq_slacks, dtype=np.float64) if bus_pq_slacks is not None else None
    n_dc = hvdc.n_dc if (hvdc is not None and hvdc.n_dc > 0) else 0

    # The C ABI receives raw pointers to these optional tables. Reject
    # a truncated table before constructing any native view of it.
    for values, expected in (
        (th_cfg, (m, 3)),
        (th_sl, (m, 4)),
        (v_cfg, (n, 3)),
        (v_sl, (n, 10)),
        (pq_cfg, (n, 6)),
        (pq_sl, (n, 16)),
        (hvdc_sol, (n_dc, 6)),
        (hvdc_aux, (n_dc, 8)),
    ):
        if values is not None and np.shape(values) != expected:
            raise ValueError(f"invalid AC auxiliary table, expected {expected}")
    use_ex = (pq_cfg is not None) or (pq_sl is not None) or (n_dc > 0)
    if terminal_limits is not None:
        if use_ex or any(x is not None for x in (_pi, th_cfg, th_sl, v_cfg, v_sl)):
            raise ValueError("terminal ratings require a hard AC admittance model")
        terminal_limits = _terminal_table(lib, grid, terminal_limits)
    if _pi is not None:
        _require_pi_refinement(lib)
        _pi = np.ascontiguousarray(_pi, dtype=np.float64)
        if use_ex or any(x is not None for x in (th_cfg, th_sl, v_cfg, v_sl)):
            raise ValueError("the pi audit requires a hard AC model")
        if _pi.shape != (m, 6):
            raise ValueError("invalid MATPOWER pi table")
    if not use_ex:
        out = np.zeros(15, dtype=np.float64)
        prefix = (n, m, ng, ends, buses)
        middle = (ang_bounds, gens_raw, float(grid.cost_scale), load, bus_sol, gen_sol, th_sol, ang_dual)
        if terminal_limits is not None:
            rc = int(lib.ng_opf_audit_terminals(*prefix, lines, terminal_limits, *middle, float(tol), out))
        elif _pi is not None:
            rc = int(lib.ng_opf_audit_pi(*prefix, _pi, *middle, float(tol), out))
        else:
            rc = int(
                lib.ng_opf_audit(
                    *prefix,
                    lines,
                    *middle,
                    th_cfg.ctypes.data if th_cfg is not None else 0,
                    th_sl.ctypes.data if th_sl is not None else 0,
                    v_cfg.ctypes.data if v_cfg is not None else 0,
                    v_sl.ctypes.data if v_sl is not None else 0,
                    float(tol),
                    out,
                )
            )
        if rc < 0:
            raise RuntimeError(f"ng_opf_audit failed with rc={rc}")
        return dict(
            ok=bool(out[0] > 0.5),
            cost=float(out[1]),
            thermal_penalty=float(out[2]),
            voltage_penalty=float(out[3]),
            total_cost=float(out[4]),
            kkt=float(out[5]),
            pf=float(out[6]),
            stationarity=float(out[7]),
            fb_box=float(out[8]),
            fb_line=float(out[9]),
            fb_angle=float(out[10]),
            ineq=float(out[11]),
            angle_violation=float(out[12]),
            max_thermal_overload_pu=float(out[13]),
            max_voltage_violation_pu=float(out[14]),
            bus_p_penalty=0.0,
            bus_q_penalty=0.0,
            hvdc_cost=0.0,
            fb_hvdc=0.0,
            max_bus_p_mismatch_pu=0.0,
            max_bus_q_mismatch_pu=0.0,
        )

    dc_ends = dc_params = dc_s = dc_a = None
    if n_dc > 0 and hvdc is not None:
        dc_ends, dc_params = hvdc.to_solver_arrays(None, grid.cost_scale)
        if dc_ends.shape != (n_dc, 2) or dc_params.shape != (n_dc, 12):
            raise ValueError("invalid HVDC equipment dimensions")
        if hvdc_sol is None:
            raise ValueError("hvdc_sol is required when auditing with hvdc links")
        dc_s = np.ascontiguousarray(hvdc_sol, dtype=np.float64)
        if hvdc_aux is not None:
            dc_a = np.ascontiguousarray(hvdc_aux, dtype=np.float64)

    out_ex = np.zeros(21, dtype=np.float64)
    rc = int(
        lib.ng_opf_audit_ex(
            n, m, ng, n_dc,
            ends, buses, lines, ang_bounds, gens_raw, float(grid.cost_scale),
            load, bus_sol, gen_sol, th_sol, ang_dual,
            th_cfg.ctypes.data if th_cfg is not None else 0,
            th_sl.ctypes.data if th_sl is not None else 0,
            v_cfg.ctypes.data if v_cfg is not None else 0,
            v_sl.ctypes.data if v_sl is not None else 0,
            pq_cfg.ctypes.data if pq_cfg is not None else 0,
            pq_sl.ctypes.data if pq_sl is not None else 0,
            dc_ends.ctypes.data if dc_ends is not None else 0,
            dc_params.ctypes.data if dc_params is not None else 0,
            dc_s.ctypes.data if dc_s is not None else 0,
            dc_a.ctypes.data if dc_a is not None else 0,
            float(tol),
            out_ex,
        )
    )
    if rc < 0:
        raise RuntimeError(f"ng_opf_audit_ex failed with rc={rc}")
    return dict(
        ok=bool(out_ex[0] > 0.5),
        cost=float(out_ex[1]),
        thermal_penalty=float(out_ex[2]),
        voltage_penalty=float(out_ex[3]),
        total_cost=float(out_ex[4]),
        kkt=float(out_ex[5]),
        pf=float(out_ex[6]),
        stationarity=float(out_ex[7]),
        fb_box=float(out_ex[8]),
        fb_line=float(out_ex[9]),
        fb_angle=float(out_ex[10]),
        ineq=float(out_ex[11]),
        angle_violation=float(out_ex[12]),
        max_thermal_overload_pu=float(out_ex[13]),
        max_voltage_violation_pu=float(out_ex[14]),
        bus_p_penalty=float(out_ex[15]),
        bus_q_penalty=float(out_ex[16]),
        hvdc_cost=float(out_ex[17]),
        fb_hvdc=float(out_ex[18]),
        max_bus_p_mismatch_pu=float(out_ex[19]),
        max_bus_q_mismatch_pu=float(out_ex[20]),
    )


class OpfSolver:
    """Single-period continuous AC-OPF solver supporting hard, 2-tier elastic TCRP,
    elastic bus P/Q mismatch slacks, native HVDC links, and zero-rebuild in-place updates
    (`update_buses`, `update_bus_shunts`, `update_lines`, `update_gens`, `set_internal_threads`)."""

    def __init__(
        self,
        grid: Grid,
        bounds: np.ndarray,
        *,
        thermal_tcrp: ThermalTcrpConfig | None = None,
        voltage_tcrp: VoltageTcrpConfig | None = None,
        bus_pq_tcrp: BusPqTcrpConfig | None = None,
        hvdc: HvdcConfig | None = None,
        terminal_limits: np.ndarray | None = None,
    ):
        self.grid = grid.copy()
        self.bounds = np.ascontiguousarray(bounds, dtype=np.float64)
        self.thermal_tcrp = thermal_tcrp if (thermal_tcrp is not None and thermal_tcrp.enabled) else None
        self.voltage_tcrp = voltage_tcrp if (voltage_tcrp is not None and voltage_tcrp.enabled) else None
        self.bus_pq_tcrp = bus_pq_tcrp if (bus_pq_tcrp is not None and bus_pq_tcrp.enabled) else None
        self.hvdc = hvdc if (hvdc is not None and hvdc.n_dc > 0) else None
        self.lib = get_library()
        n, m, ng = self.grid.nb, self.grid.ne, self.grid.ng
        self._terminal_limits = None
        if terminal_limits is not None:
            if any(x is not None for x in (self.thermal_tcrp, self.voltage_tcrp, self.bus_pq_tcrp, self.hvdc)):
                raise ValueError("terminal ratings require a hard AC model")
            self._terminal_limits = _terminal_table(self.lib, self.grid, terminal_limits).copy()
        self.n, self.m, self.ng = n, m, ng
        self.rated = self.grid.has_rate_mask.copy()

        ends = np.ascontiguousarray(np.column_stack((self.grid.f_idx, self.grid.t_idx)), dtype=np.uintp)
        amin = np.where(self.grid.non_slack_mask, -np.inf, 0.0)
        amax = np.where(self.grid.non_slack_mask, np.inf, 0.0)
        buses = np.ascontiguousarray(
            np.column_stack((self.grid.gs_pu, self.grid.bs_pu, self.grid.vm_min, self.grid.vm_max, amin, amax)),
            dtype=np.float64,
        )
        lines = np.ascontiguousarray(
            np.column_stack(
                (
                    self.grid.Gff,
                    self.grid.Bff,
                    self.grid.Gft,
                    self.grid.Bft,
                    self.grid.Gtt,
                    self.grid.Btt,
                    self.grid.Gtf,
                    self.grid.Btf,
                    np.where(self.rated, self.grid.rate_a_sq, np.inf),
                )
            ),
            dtype=np.float64,
        )
        gens = np.ascontiguousarray(
            np.column_stack(
                (
                    self.grid.gen_bus_idx.astype(np.float64),
                    self.grid.pg_min,
                    self.grid.pg_max,
                    self.grid.qg_min,
                    self.grid.qg_max,
                    self.grid.c2 / self.grid.cost_scale,
                    self.grid.c1 / self.grid.cost_scale,
                )
            ),
            dtype=np.float64,
        )
        n_dc = self.hvdc.n_dc if self.hvdc is not None else 0
        if n_dc > 0 and self.hvdc is not None:
            dc_ends, dc_params = self.hvdc.to_solver_arrays(None, self.grid.cost_scale)
            dc_ends_ptr = dc_ends.ctypes.data
            dc_params_ptr = dc_params.ctypes.data
        else:
            dc_ends = dc_params = None
            dc_ends_ptr = 0
            dc_params_ptr = 0

        self.ptr = self.lib.ng_opfs_create(
            n, m, ng, n_dc, ends, buses, lines, gens, dc_ends_ptr, dc_params_ptr
        )
        if not self.ptr:
            raise RuntimeError("ng_opfs_create failed")
        weakref.finalize(self, self.lib.ng_opfs_destroy, self.ptr)
        if self._terminal_limits is not None:
            if self.lib.ng_opfs_set_terminal_limits(self.ptr, self.m, self._terminal_limits.ctypes.data):
                raise ValueError("invalid terminal rating or voltage interval")
        self._lock = Lock()
        self._cached_start_v: tuple[np.ndarray, np.ndarray] | None = None
        self._ends = ends

        if self.thermal_tcrp is not None or self.voltage_tcrp is not None or self.bus_pq_tcrp is not None:
            self._sync_soft_tcrp()

    def symbolic_plan_id(self) -> int:
        """Return the internal `Arc<SymbolicPlan>` identity (invariant across in-place updates)."""
        return int(self.lib.ng_opfs_plan_id(self.ptr))

    def _sync_soft_tcrp(self) -> None:
        th_arr = (
            self.thermal_tcrp.to_solver_array(self.grid)
            if (self.thermal_tcrp is not None and self.thermal_tcrp.enabled)
            else None
        )
        v_arr = (
            self.voltage_tcrp.to_solver_array(self.grid)
            if (self.voltage_tcrp is not None and self.voltage_tcrp.enabled)
            else None
        )
        pq_arr = (
            self.bus_pq_tcrp.to_solver_array(self.grid)
            if (self.bus_pq_tcrp is not None and self.bus_pq_tcrp.enabled)
            else None
        )
        rc = int(
            self.lib.ng_opfs_set_soft_tcrp(
                self.ptr,
                th_arr.ctypes.data if th_arr is not None else 0,
                v_arr.ctypes.data if v_arr is not None else 0,
                pq_arr.ctypes.data if pq_arr is not None else 0,
            )
        )
        if rc != 0:
            raise ValueError(f"ng_opfs_set_soft_tcrp failed: rc={rc}")

    def set_thermal_tcrp(self, cfg: ThermalTcrpConfig | None) -> None:
        """Enable, update, or disable 2-tier elastic thermal TCRP slacks."""
        with self._lock:
            if self._terminal_limits is not None and cfg is not None and cfg.enabled:
                raise ValueError("terminal ratings require a hard AC model")
            self.thermal_tcrp = cfg if (cfg is not None and cfg.enabled) else None
            self._sync_soft_tcrp()

    def set_voltage_tcrp(self, cfg: VoltageTcrpConfig | None) -> None:
        """Enable, update, or disable 2-tier elastic bus voltage TCRP slacks."""
        with self._lock:
            if self._terminal_limits is not None and cfg is not None and cfg.enabled:
                raise ValueError("terminal ratings require a hard AC model")
            self.voltage_tcrp = cfg if (cfg is not None and cfg.enabled) else None
            self._sync_soft_tcrp()

    def set_bus_pq_tcrp(self, cfg: BusPqTcrpConfig | None) -> None:
        """Enable, update, or disable elastic bus P/Q mismatch slacks on this solver."""
        with self._lock:
            if self._terminal_limits is not None and cfg is not None and cfg.enabled:
                raise ValueError("terminal ratings require a hard AC model")
            self.bus_pq_tcrp = cfg if (cfg is not None and cfg.enabled) else None
            self._sync_soft_tcrp()

    def set_hvdc(self, hvdc: HvdcConfig | None) -> None:
        """Configure or clear native HVDC links on this solver (in-place when endpoints match)."""
        with self._lock:
            if self._terminal_limits is not None and hvdc is not None and hvdc.n_dc:
                raise ValueError("terminal ratings require a hard AC model")
            if hvdc is None or hvdc.n_dc == 0:
                rc = int(self.lib.ng_opfs_set_hvdc(self.ptr, 0, 0, 0))
                if rc != 0:
                    raise ValueError(f"ng_opfs_set_hvdc(0) failed: rc={rc}")
                self.hvdc = None
            else:
                dc_ends, dc_params = hvdc.to_solver_arrays(None, self.grid.cost_scale)
                rc = int(
                    self.lib.ng_opfs_set_hvdc(
                        self.ptr, hvdc.n_dc, dc_ends.ctypes.data, dc_params.ctypes.data
                    )
                )
                if rc != 0:
                    raise ValueError(f"ng_opfs_set_hvdc failed: rc={rc}")
                self.hvdc = hvdc

    def set_internal_threads(self, n_threads: int) -> None:
        """Configure intra-solve thread count without rebuilding `SymbolicPlan`."""
        with self._lock:
            rc = int(self.lib.ng_opfs_set_internal_threads(self.ptr, int(n_threads)))
            if rc != 0:
                raise RuntimeError(f"ng_opfs_set_internal_threads failed: rc={rc}")

    def update_buses(
        self,
        buses: np.ndarray | None = None,
        *,
        gs_pu: np.ndarray | None = None,
        bs_pu: np.ndarray | None = None,
        vm_min: np.ndarray | None = None,
        vm_max: np.ndarray | None = None,
    ) -> None:
        """Update bus parameters `[gs, bs, vmin, vmax, amin, amax]` in-place (zero `SymbolicPlan` rebuild)."""
        with self._lock:
            if buses is None:
                columns = []
                for key, update in (("gs_pu", gs_pu), ("bs_pu", bs_pu), ("vm_min", vm_min), ("vm_max", vm_max)):
                    values = getattr(self.grid, key) if update is None else update
                    if np.shape(values) != (self.n,):
                        raise ValueError(f"{key} must have length {self.n}")
                    columns.append(values)
                amin = np.where(self.grid.non_slack_mask, -np.inf, 0.0)
                amax = np.where(self.grid.non_slack_mask, np.inf, 0.0)
                buses = np.column_stack((*columns, amin, amax))
            arr = np.ascontiguousarray(buses, dtype=np.float64)
            if arr.shape != (self.n, 6):
                raise ValueError(f"buses must have shape ({self.n}, 6), got {arr.shape}")
            if self._terminal_limits is not None and (
                not np.array_equal(arr[:, 2], self.grid.vm_min) or not np.array_equal(arr[:, 3], self.grid.vm_max)
            ):
                raise ValueError("rebuild terminal limits before changing the voltage interval")
            rc = int(self.lib.ng_opfs_update_buses(self.ptr, arr))
            if rc != 0:
                raise ValueError(f"ng_opfs_update_buses failed: rc={rc}")
            self.grid.gs_pu, self.grid.bs_pu, self.grid.vm_min, self.grid.vm_max = arr[:, :4].T.copy()

    def update_bus_shunts(
        self,
        gs_pu: np.ndarray,
        bs_pu: np.ndarray | None = None,
    ) -> None:
        """Update bus shunts `[gs, bs]` in-place (zero `SymbolicPlan` rebuild).

        Pass either `(gs_pu, bs_pu)` (two `(nb,)` arrays) or a single `(nb, 2)` `[gs, bs]` array.
        """
        if bs_pu is None:
            sh = np.ascontiguousarray(gs_pu, dtype=np.float64)
            if sh.shape != (self.n, 2):
                raise ValueError(f"shunts must have shape ({self.n}, 2), got {sh.shape}")
        else:
            sh = np.ascontiguousarray(
                np.column_stack((np.asarray(gs_pu, dtype=np.float64), np.asarray(bs_pu, dtype=np.float64))),
                dtype=np.float64,
            )
            if sh.shape != (self.n, 2):
                raise ValueError(f"gs_pu/bs_pu must have length {self.n}, got {sh.shape}")
        with self._lock:
            rc = int(self.lib.ng_opfs_update_bus_shunts(self.ptr, sh))
            if rc != 0:
                raise ValueError(f"ng_opfs_update_bus_shunts failed: rc={rc}")
            self.grid.gs_pu = sh[:, 0].copy()
            self.grid.bs_pu = sh[:, 1].copy()

    def update_lines(
        self,
        lines: np.ndarray,
        *,
        tap_ratio: np.ndarray | None = None,
        shift_rad: np.ndarray | None = None,
    ) -> None:
        """Update branch admittances & squared thermal ratings `(ne, 9)` in-place (zero `SymbolicPlan` rebuild)."""
        arr = np.ascontiguousarray(lines, dtype=np.float64)
        if arr.shape != (self.m, 9):
            raise ValueError(f"lines must have shape ({self.m}, 9), got {arr.shape}")
        with self._lock:
            if self._terminal_limits is not None:
                raise ValueError("rebuild terminal limits before replacing line data")
            rc = int(self.lib.ng_opfs_update_lines(self.ptr, arr))
            if rc != 0:
                raise ValueError(f"ng_opfs_update_lines failed: rc={rc}")
            self.grid.Gff = arr[:, 0].copy()
            self.grid.Bff = arr[:, 1].copy()
            self.grid.Gft = arr[:, 2].copy()
            self.grid.Bft = arr[:, 3].copy()
            self.grid.Gtt = arr[:, 4].copy()
            self.grid.Btt = arr[:, 5].copy()
            self.grid.Gtf = arr[:, 6].copy()
            self.grid.Btf = arr[:, 7].copy()
            rsq = arr[:, 8]
            rated = np.isfinite(rsq) & (rsq > 0.0)
            self.grid.has_rate_mask = rated.copy()
            self.grid.rate_a_sq = np.where(rated, rsq, 0.0)
            self.grid.rate_a = np.where(rated, np.sqrt(np.maximum(rsq, 0.0)), 0.0)
            self.rated = rated.copy()
            if tap_ratio is not None:
                self.grid.tap_ratio = np.ascontiguousarray(tap_ratio, dtype=np.float64).copy()
                self._cached_start_v = None
            if shift_rad is not None:
                self.grid.shift_rad = np.ascontiguousarray(shift_rad, dtype=np.float64).copy()
                self._cached_start_v = None
            if self.thermal_tcrp is not None and self.thermal_tcrp.enabled:
                self._sync_soft_tcrp()

    def update_gens(
        self,
        gens: np.ndarray | None = None,
        *,
        pg_min: np.ndarray | None = None,
        pg_max: np.ndarray | None = None,
        qg_min: np.ndarray | None = None,
        qg_max: np.ndarray | None = None,
        c2: np.ndarray | None = None,
        c1: np.ndarray | None = None,
        c0: np.ndarray | None = None,
        already_scaled: bool = False,
    ) -> None:
        """Update generator bounds & costs in-place (zero `SymbolicPlan` rebuild).

        Pass either `gens` `(ng, 7)` = `[bus_orig, pmin, pmax, qmin, qmax, c2, c1]`
        (raw `$` unless `already_scaled=True`) or any subset of keyword arrays.
        """
        cs = float(self.grid.cost_scale)
        with self._lock:
            if gens is not None:
                arr = np.asarray(gens, dtype=np.float64)
                if arr.shape != (self.ng, 7):
                    raise ValueError(f"gens must have shape ({self.ng}, 7), got {arr.shape}")
                scaled = np.ascontiguousarray(arr, dtype=np.float64).copy()
                if not already_scaled:
                    scaled[:, 5] /= cs
                    scaled[:, 6] /= cs
                rc = int(self.lib.ng_opfs_update_gens(self.ptr, scaled))
                if rc != 0:
                    raise ValueError(f"ng_opfs_update_gens failed: rc={rc}")
                self.grid.gen_bus_idx = arr[:, 0].astype(np.int64)
                self.grid.pg_min = arr[:, 1].copy()
                self.grid.pg_max = arr[:, 2].copy()
                self.grid.qg_min = arr[:, 3].copy()
                self.grid.qg_max = arr[:, 4].copy()
                self.grid.free_pg_mask = self.grid.pg_max > self.grid.pg_min
                self.grid.free_qg_mask = self.grid.qg_max > self.grid.qg_min
                self.grid.c2 = (scaled[:, 5] * cs).copy()
                self.grid.c1 = (scaled[:, 6] * cs).copy()
                if c0 is not None:
                    self.grid.c0 = np.ascontiguousarray(c0, dtype=np.float64).copy()
                return

            new_pmin = self.grid.pg_min if pg_min is None else np.asarray(pg_min, dtype=np.float64)
            new_pmax = self.grid.pg_max if pg_max is None else np.asarray(pg_max, dtype=np.float64)
            new_qmin = self.grid.qg_min if qg_min is None else np.asarray(qg_min, dtype=np.float64)
            new_qmax = self.grid.qg_max if qg_max is None else np.asarray(qg_max, dtype=np.float64)
            if c2 is None:
                new_c2_s = self.grid.c2 / cs
            else:
                new_c2_s = np.asarray(c2, dtype=np.float64) if already_scaled else np.asarray(c2, dtype=np.float64) / cs
            if c1 is None:
                new_c1_s = self.grid.c1 / cs
            else:
                new_c1_s = np.asarray(c1, dtype=np.float64) if already_scaled else np.asarray(c1, dtype=np.float64) / cs

            scaled = np.ascontiguousarray(
                np.column_stack(
                    (
                        self.grid.gen_bus_idx.astype(np.float64),
                        new_pmin,
                        new_pmax,
                        new_qmin,
                        new_qmax,
                        new_c2_s,
                        new_c1_s,
                    )
                ),
                dtype=np.float64,
            )
            rc = int(self.lib.ng_opfs_update_gens(self.ptr, scaled))
            if rc != 0:
                raise ValueError(f"ng_opfs_update_gens failed: rc={rc}")
            self.grid.pg_min = new_pmin.copy()
            self.grid.pg_max = new_pmax.copy()
            self.grid.qg_min = new_qmin.copy()
            self.grid.qg_max = new_qmax.copy()
            self.grid.free_pg_mask = self.grid.pg_max > self.grid.pg_min
            self.grid.free_qg_mask = self.grid.qg_max > self.grid.qg_min
            self.grid.c2 = (new_c2_s * cs).copy()
            self.grid.c1 = (new_c1_s * cs).copy()
            if c0 is not None:
                self.grid.c0 = np.ascontiguousarray(c0, dtype=np.float64).copy()

    def _transformer_start(self, demand: np.ndarray) -> OpfPoint:
        g = self.grid
        n, m, ng = g.nb, g.ne, g.ng
        if self._cached_start_v is None:
            weights = np.ascontiguousarray(g.Gft**2 + g.Bft**2, dtype=np.float64)
            log_tap = np.ascontiguousarray(np.log(g.tap_ratio), dtype=np.float64)
            shift = _wrap_shift_rad(g.shift_rad)
            vm_o = np.empty(n, dtype=np.float64)
            va_o = np.empty(n, dtype=np.float64)
            slack_o = int(g.slack_idx[0])
            rc = int(
                self.lib.ng_opf_transformer_start_standalone(
                    n, m, self._ends, weights, log_tap, shift, slack_o, vm_o, va_o
                )
            )
            if rc == 0 and np.isfinite(vm_o).all() and np.isfinite(va_o).all() and (vm_o > 0.0).all():
                self._cached_start_v = (vm_o, va_o)
            else:
                self._cached_start_v = (np.ones(n, dtype=np.float64), np.zeros(n, dtype=np.float64))
        vm, va = self._cached_start_v
        lower = g.pg_min
        cap = g.pg_max - lower
        cap_sum = float(cap.sum())
        if cap_sum > 1e-12:
            p = lower + cap * ((1.02 * float(demand[:n].sum()) - float(lower.sum())) / cap_sum)
        else:
            p = lower.copy()
        q = np.clip(np.zeros(ng), g.qg_min, g.qg_max)
        return OpfPoint(
            x=np.r_[vm, va, p, q],
            lam_g=np.r_[np.full(n, -0.3), np.zeros(n + 2 * int(self.rated.sum()))],
            lam_x=np.zeros(2 * (n + ng)),
            angle=np.zeros(g.ne),
        )

    def _pack_start(self, start: OpfPoint):
        n, m, ng = self.n, self.m, self.ng
        vm, va, pg, qg = np.split(start.x, [n, 2 * n, 2 * n + ng])
        mv, ma, mp, mq = np.split(start.lam_x, [n, 2 * n, 2 * n + ng])
        lp, lq, mu = np.split(start.lam_g, [n, 2 * n])
        bus_o = np.ascontiguousarray(np.column_stack((vm, va, lp, lq, mv, ma)), dtype=np.float64)
        gen_arr = np.ascontiguousarray(np.column_stack((pg, qg, mp, mq)), dtype=np.float64)
        th_arr = np.zeros((m, 2), dtype=np.float64)
        if int(self.rated.sum()) > 0 and mu.size == 2 * int(self.rated.sum()):
            th_arr[self.rated] = mu.reshape(2, -1).T
        ang_col = start.angle if start.angle is not None else np.zeros(m, dtype=np.float64)
        rows = np.ascontiguousarray(np.c_[self.bounds, ang_col], dtype=np.float64)
        return bus_o, gen_arr, th_arr, rows

    def _unpack_point(self, bus_o, gen_arr, th_arr, rows) -> OpfPoint:
        return OpfPoint._from_solver_tables(bus_o, gen_arr, th_arr, self.rated, rows[:, 2])

    def _solve_precise(self, demand, tol, max_steps, pi):
        """Refine a hard solve. Judge every candidate by the audited KKT norm."""
        if self._terminal_limits is not None:
            raise ValueError("MATPOWER pi refinement is incompatible with per-terminal limits")
        if any(x is not None for x in (self.thermal_tcrp, self.voltage_tcrp, self.bus_pq_tcrp, self.hvdc)):
            raise ValueError("hard refinement requires an AC grid without elastic slacks or HVDC")
        _require_pi_refinement(self.lib)
        pi = np.ascontiguousarray(pi, dtype=np.float64)
        t0 = perf_counter()
        if pi.shape != (self.m, 6):
            raise ValueError("invalid MATPOWER pi table")

        def measure(point, threshold=1e-5):
            return audit_ac_opf(self.grid, point, demand, self.bounds, tol=threshold, _pi=pi)

        base = self.solve(demand, tol=1e-7, max_steps=max_steps)
        if base["ok"]:
            base["audit"] = measure(base["point"])
        trials = []
        best = base
        iterations = max(0, base["iters"])
        n, m, ng = self.n, self.m, self.ng
        ends, buses, lines, _, gens, _, load = _pack_raw_tables(self.grid, self.bounds, demand)

        def score(result):
            audit = result.get("audit") or {}
            errors = (audit.get("kkt", np.inf), audit.get("ineq", np.inf))
            if result.get("point") is None or not audit.get("ok") or not np.isfinite(errors).all():
                return np.inf
            return max(errors)

        # A near-boundary step first, then a smaller push from the best
        # complete candidate. The remaining steps restart from the seed.
        phases = (
            (1e-8, 1e-6, 32, False),
            (1e-10, 1e-8, 18, True),
            (1e-11, 1e-10, 48, False),
            (1e-6, 1e-8, 38, False),
            (1e-4, 1e-6, 56, False),
        )
        for push, damping, steps, resume in phases:
            if score(best) < tol or not base["ok"]:
                break
            bus, gen, th, rows = self._pack_start((best if resume else base)["point"])
            with self._lock:
                rc = int(
                    self.lib.ng_opfs_solve(
                        self.ptr,
                        load,
                        bus,
                        gen,
                        th,
                        rows.ctypes.data,
                        0,
                        min(steps, max_steps),
                        damping,
                        0.4 * tol,
                        push,
                        0,
                    )
                )
            # A restart status records how the IPM stopped. The returned
            # candidate, corrected or not, must pass both independent audits.
            iterations += rc if rc >= 0 else -rc - 1
            record = {"push": push, "ipm_status": rc}
            trials.append(record)
            if not all(np.isfinite(arr).all() for arr in (bus, gen, th, rows[:, 2])):
                continue
            angle = rows[:, 2].copy()
            for correction in range(4):
                if correction:
                    status = self.lib.ng_opf_polish_hard(
                        n,
                        m,
                        ng,
                        ends,
                        buses,
                        lines,
                        pi,
                        gens,
                        load,
                        bus,
                        gen,
                        th,
                        angle,
                        tol,
                    )
                    if status:
                        break
                point = self._unpack_point(bus, gen, th, rows)
                audit = measure(point)
                if not np.isfinite([audit["kkt"], audit["ineq"]]).all():
                    break
                residual = max(audit["kkt"], audit["ineq"])
                record.setdefault("residual", []).append(residual)
                if audit["ok"] and residual < score(best):
                    best = dict(
                        base,
                        ok=True,
                        point=point,
                        audit=audit,
                        refinement_index=len(trials) - 1,
                        price_corrections=correction,
                        recovery=False,
                    )
                if score(best) < tol or residual > 2e-6:
                    break
        if score(best) >= tol:
            cold = self.solve(demand, tol=tol, max_steps=max_steps)
            if cold["ok"]:
                cold["audit"] = measure(cold["point"])
            trials.append({"cold": True, "ipm_status": cold["iters"]})
            iterations += max(0, cold["iters"])
            if score(cold) < score(best):
                best = dict(cold, refinement_index=len(trials) - 1)
        result = dict(
            best,
            refinement=trials,
            iters=iterations,
            seed_iters=base["iters"],
            wall_ms=(perf_counter() - t0) * 1000.0,
        )
        if best.get("point") is not None:
            result["audit"] = measure(best["point"], tol)
            result["normalized_audit"] = audit_ac_opf(self.grid, best["point"], demand, self.bounds, tol=1e-7)
            if not result["normalized_audit"]["ok"]:
                result.update(ok=False, point=None, reason="normalized AC audit failed")
                return result
        if score(result) >= tol:
            result.update(
                ok=False, point=None, reason="audited residual did not meet the requested tolerance"
            )
        return result

    def solve(
        self,
        demand: np.ndarray,
        *,
        tol: float = 1e-6,
        max_steps: int = 240,
        damping: float = 1e-6,
        warm_start: OpfPoint | None = None,
        hvdc_warm_start: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Solve AC-OPF (hard, elastic TCRP, bus P/Q slacks, and/or HVDC) and audit with Rust KKT verifier."""
        t0 = perf_counter()
        n, m, ng = self.n, self.m, self.ng
        th_soft = self.thermal_tcrp is not None and self.thermal_tcrp.enabled
        v_soft = self.voltage_tcrp is not None and self.voltage_tcrp.enabled
        pq_soft = self.bus_pq_tcrp is not None and self.bus_pq_tcrp.enabled
        n_dc = self.hvdc.n_dc if (self.hvdc is not None and self.hvdc.n_dc > 0) else 0

        cold_start: OpfPoint | None = None

        def _get_cold() -> OpfPoint:
            nonlocal cold_start
            if cold_start is None:
                cold_start = self._transformer_start(demand)
            return cold_start

        if warm_start is not None:
            attempts: list[tuple[OpfPoint | None, np.ndarray | None, bool]] = [
                (warm_start, hvdc_warm_start, False),
                (None, None, False),
                (None, None, True),
            ]
        else:
            attempts = [(None, None, False), (None, None, True)]

        def _call_solve(load_o, bus_o, gen_arr, th_arr, steps_k, damp_k, tol_k, push_k, rows_k, rec_k, hvdc_io):
            return int(
                self.lib.ng_opfs_solve(
                    self.ptr,
                    load_o,
                    bus_o,
                    gen_arr,
                    th_arr,
                    rows_k.ctypes.data,
                    hvdc_io.ctypes.data if hvdc_io is not None else 0,
                    steps_k,
                    damp_k,
                    tol_k,
                    push_k,
                    1 if rec_k else 0,
                )
            )

        def _read_aux(iters_k: int):
            th_sl = None
            if th_soft and iters_k >= 0:
                th_sl = np.zeros((m, 4), dtype=np.float64)
                self.lib.ng_opfs_get_thermal_slacks(self.ptr, th_sl)
            v_sl = None
            if v_soft and iters_k >= 0:
                v_sl = np.zeros((n, 10), dtype=np.float64)
                self.lib.ng_opfs_get_voltage_slacks(self.ptr, v_sl)
            pq_sl = None
            if pq_soft and iters_k >= 0:
                pq_sl = np.zeros((n, 16), dtype=np.float64)
                self.lib.ng_opfs_get_bus_pq_slacks(self.ptr, pq_sl)
            dc_aux = None
            if n_dc > 0 and iters_k >= 0:
                dc_aux = np.zeros((n_dc, 8), dtype=np.float64)
                self.lib.ng_opfs_get_hvdc_aux(self.ptr, dc_aux)
            return th_sl, v_sl, pq_sl, dc_aux

        def _pack_result(pt_k, au_k, it_k, rec_k, th_sl, v_sl, pq_sl, dc_sol, dc_aux):
            p_mis = (
                (pq_sl[:, 0] + pq_sl[:, 1] - pq_sl[:, 2] - pq_sl[:, 3]).copy()
                if pq_sl is not None
                else None
            )
            q_mis = (
                (pq_sl[:, 8] + pq_sl[:, 9] - pq_sl[:, 10] - pq_sl[:, 11]).copy()
                if pq_sl is not None
                else None
            )
            return dict(
                ok=True,
                point=pt_k,
                audit=au_k,
                iters=it_k,
                recovery=rec_k,
                wall_ms=(perf_counter() - t0) * 1000.0,
                thermal_slacks=th_sl,
                voltage_slacks=v_sl,
                bus_pq_slacks=pq_sl,
                bus_p_mismatch=p_mis,
                bus_q_mismatch=q_mis,
                hvdc_sol=dc_sol,
                hvdc_aux=dc_aux,
            )

        last_audit: dict[str, Any] = dict(ok=False, kkt=float("inf"))
        load_o = np.ascontiguousarray(demand.reshape(2, n).T, dtype=np.float64)
        for ws_pt, ws_hvdc, recovery in attempts:
            start = ws_pt if ws_pt is not None else _get_cold()
            bus_o, gen_arr, th_arr, rows = self._pack_start(start)
            if n_dc > 0 and self.hvdc is not None:
                hvdc_io = (
                    np.ascontiguousarray(ws_hvdc, dtype=np.float64).copy()
                    if ws_hvdc is not None
                    else self.hvdc.initial_state()
                )
            else:
                hvdc_io = None

            with self._lock:
                iters = _call_solve(
                    load_o, bus_o, gen_arr, th_arr, max_steps, damping, tol, 0.2, rows, recovery, hvdc_io
                )
                th_sl, v_sl, pq_sl, dc_aux = _read_aux(iters)

            if iters < 0:
                continue

            pt = self._unpack_point(bus_o, gen_arr, th_arr, rows)
            dc_sol = hvdc_io.copy() if hvdc_io is not None else None
            audit = audit_ac_opf(
                self.grid,
                pt,
                demand,
                self.bounds,
                terminal_limits=self._terminal_limits,
                thermal_tcrp=self.thermal_tcrp,
                thermal_slacks=th_sl,
                voltage_tcrp=self.voltage_tcrp,
                voltage_slacks=v_sl,
                bus_pq_tcrp=self.bus_pq_tcrp,
                bus_pq_slacks=pq_sl,
                hvdc=self.hvdc,
                hvdc_sol=dc_sol,
                hvdc_aux=dc_aux,
            )
            last_audit = audit
            if audit["ok"]:
                return _pack_result(pt, audit, iters, recovery, th_sl, v_sl, pq_sl, dc_sol, dc_aux)

            # High-LMP recenter safeguard
            lp_abs = np.abs(pt.lam_g[:n])
            lp_floor = max(float(np.median(lp_abs)), 1.0)
            if th_soft and self.thermal_tcrp is not None:
                c2_s = self.thermal_tcrp.tier2_slope_per_mva * float(self.grid.base_mva) / float(self.grid.cost_scale)
                lp_floor = max(lp_floor, c2_s)
            if pq_soft and self.bus_pq_tcrp is not None:
                c_p_s = max(self.bus_pq_tcrp.p_tier1_slope_per_pu, self.bus_pq_tcrp.p_tier2_slope_per_pu) / float(self.grid.cost_scale)
                lp_floor = max(lp_floor, c_p_s)
            if float(np.max(lp_abs)) > 1e3 * lp_floor:
                bus_rc = bus_o.copy()
                bus_rc[:, 1] *= 0.9
                gen_rc = gen_arr.copy()
                th_rc = th_arr.copy()
                rows_rc = rows.copy()
                hvdc_rc = hvdc_io.copy() if hvdc_io is not None else None
                with self._lock:
                    it_rc = _call_solve(
                        load_o, bus_rc, gen_rc, th_rc, 64, damping, tol, 1.0, rows_rc, False, hvdc_rc
                    )
                    th_sl_rc, v_sl_rc, pq_sl_rc, dc_aux_rc = _read_aux(it_rc)
                if it_rc >= 0:
                    pt_rc = self._unpack_point(bus_rc, gen_rc, th_rc, rows_rc)
                    dc_sol_rc = hvdc_rc.copy() if hvdc_rc is not None else None
                    au_rc = audit_ac_opf(
                        self.grid,
                        pt_rc,
                        demand,
                        self.bounds,
                        terminal_limits=self._terminal_limits,
                        thermal_tcrp=self.thermal_tcrp,
                        thermal_slacks=th_sl_rc,
                        voltage_tcrp=self.voltage_tcrp,
                        voltage_slacks=v_sl_rc,
                        bus_pq_tcrp=self.bus_pq_tcrp,
                        bus_pq_slacks=pq_sl_rc,
                        hvdc=self.hvdc,
                        hvdc_sol=dc_sol_rc,
                        hvdc_aux=dc_aux_rc,
                    )
                    if au_rc["ok"]:
                        return _pack_result(
                            pt_rc, au_rc, it_rc, recovery, th_sl_rc, v_sl_rc, pq_sl_rc, dc_sol_rc, dc_aux_rc
                        )

        return dict(
            ok=False,
            point=None,
            audit=last_audit,
            iters=-1,
            recovery=True,
            wall_ms=(perf_counter() - t0) * 1000.0,
            thermal_slacks=None,
            voltage_slacks=None,
            bus_pq_slacks=None,
            bus_p_mismatch=None,
            bus_q_mismatch=None,
            hvdc_sol=None,
            hvdc_aux=None,
        )


class BatchOpfSolver:
    """Parallel multi-period AC-OPF solver (`native-grid-core::batch`, Rayon).

    Builds the min-fill bus ordering and supernodal `Arc<SymbolicPlan>` ONCE, then solves
    arbitrary `T`-period batches in parallel with per-period loads, bus shunts/bounds,
    branch admittances/rates, generator bounds/costs, HVDC bounds/params, elastic TCRP
    thermal/voltage/bus-P/Q slacks, angle limits, warm starts, and automatic recovery.
    """

    def __init__(
        self,
        grid: Grid,
        bounds: np.ndarray | None = None,
        *,
        hvdc: HvdcConfig | None = None,
        thermal_tcrp: ThermalTcrpConfig | None = None,
        voltage_tcrp: VoltageTcrpConfig | None = None,
        bus_pq_tcrp: BusPqTcrpConfig | None = None,
    ):
        self.grid: Grid | None = grid.copy()
        self.lib = get_library()
        n, m, ng = grid.nb, grid.ne, grid.ng
        self.nb, self.ne, self.ng = n, m, ng
        self.cost_scale = float(grid.cost_scale)
        self.base_mva = float(grid.base_mva)
        self.bounds = (
            np.ascontiguousarray(bounds, dtype=np.float64) if bounds is not None else None
        )
        self.default_thermal_tcrp = thermal_tcrp
        self.default_voltage_tcrp = voltage_tcrp
        self.default_bus_pq_tcrp = bus_pq_tcrp
        self.hvdc = hvdc if (hvdc is not None and hvdc.n_dc > 0) else None
        self.n_dc = self.hvdc.n_dc if self.hvdc is not None else 0

        ends = np.ascontiguousarray(np.column_stack((grid.f_idx, grid.t_idx)), dtype=np.uintp)
        amin = np.where(grid.non_slack_mask, -np.inf, 0.0)
        amax = np.where(grid.non_slack_mask, np.inf, 0.0)
        buses = np.ascontiguousarray(
            np.column_stack((grid.gs_pu, grid.bs_pu, grid.vm_min, grid.vm_max, amin, amax)),
            dtype=np.float64,
        )
        lines = np.ascontiguousarray(
            np.column_stack(
                (
                    grid.Gff,
                    grid.Bff,
                    grid.Gft,
                    grid.Bft,
                    grid.Gtt,
                    grid.Btt,
                    grid.Gtf,
                    grid.Btf,
                    np.where(grid.has_rate_mask, grid.rate_a_sq, np.inf),
                )
            ),
            dtype=np.float64,
        )
        gens = np.ascontiguousarray(
            np.column_stack(
                (
                    grid.gen_bus_idx.astype(np.float64),
                    grid.pg_min,
                    grid.pg_max,
                    grid.qg_min,
                    grid.qg_max,
                    grid.c2 / grid.cost_scale,
                    grid.c1 / grid.cost_scale,
                )
            ),
            dtype=np.float64,
        )
        if self.n_dc > 0 and self.hvdc is not None:
            dc_ends, dc_params = self.hvdc.to_solver_arrays(None, grid.cost_scale)
            dc_ends_ptr = dc_ends.ctypes.data
            dc_params_ptr = dc_params.ctypes.data
        else:
            dc_ends = dc_params = None
            dc_ends_ptr = 0
            dc_params_ptr = 0

        self._ends = ends
        self._base_lines = lines
        self.ptr = self.lib.ng_batch_opf_create(
            n, m, ng, self.n_dc, ends, buses, lines, gens, dc_ends_ptr, dc_params_ptr
        )
        if not self.ptr:
            raise RuntimeError("ng_batch_opf_create failed")
        weakref.finalize(self, self.lib.ng_batch_opf_destroy, self.ptr)

    @classmethod
    def from_raw(
        cls,
        ends: np.ndarray,
        buses: np.ndarray,
        lines: np.ndarray,
        gens: np.ndarray,
        *,
        bounds: np.ndarray | None = None,
        hvdc_ends: np.ndarray | None = None,
        hvdc_params: np.ndarray | None = None,
        cost_scale: float = 1.0,
        base_mva: float = 100.0,
    ) -> "BatchOpfSolver":
        """Construct directly from contiguous original-index NumPy tables (zero `Grid` overhead)."""
        obj = cls.__new__(cls)
        obj.grid = None
        obj.lib = get_library()
        ends_a = np.ascontiguousarray(ends, dtype=np.uintp)
        buses_a = np.ascontiguousarray(buses, dtype=np.float64)
        lines_a = np.ascontiguousarray(lines, dtype=np.float64)
        gens_a = np.ascontiguousarray(gens, dtype=np.float64)
        if ends_a.ndim != 2 or ends_a.shape[1] != 2:
            raise ValueError(f"ends must have shape (ne, 2), got {ends_a.shape}")
        if buses_a.ndim != 2 or buses_a.shape[1] != 6:
            raise ValueError(f"buses must have shape (nb, 6), got {buses_a.shape}")
        if lines_a.ndim != 2 or lines_a.shape[1] != 9:
            raise ValueError(f"lines must have shape (ne, 9), got {lines_a.shape}")
        if gens_a.ndim != 2 or gens_a.shape[1] != 7:
            raise ValueError(f"gens must have shape (ng, 7), got {gens_a.shape}")
        n = int(buses_a.shape[0])
        m = int(lines_a.shape[0])
        ng = int(gens_a.shape[0])
        if ends_a.shape[0] != m:
            raise ValueError(f"ends length {ends_a.shape[0]} != lines length {m}")

        if hvdc_ends is not None and len(hvdc_ends) > 0:
            dc_e = np.ascontiguousarray(hvdc_ends, dtype=np.uintp)
            dc_p = np.ascontiguousarray(hvdc_params, dtype=np.float64)
            n_dc = int(dc_e.shape[0])
            if dc_e.shape != (n_dc, 2) or dc_p.shape != (n_dc, 12):
                raise ValueError("hvdc_ends must be (n_dc, 2) and hvdc_params (n_dc, 12)")
            dc_e_ptr = dc_e.ctypes.data
            dc_p_ptr = dc_p.ctypes.data
        else:
            n_dc = 0
            dc_e_ptr = 0
            dc_p_ptr = 0

        obj.nb, obj.ne, obj.ng, obj.n_dc = n, m, ng, n_dc
        obj.cost_scale = float(cost_scale)
        obj.base_mva = float(base_mva)
        obj.bounds = np.ascontiguousarray(bounds, dtype=np.float64) if bounds is not None else None
        obj.default_thermal_tcrp = None
        obj.default_voltage_tcrp = None
        obj.default_bus_pq_tcrp = None
        obj.hvdc = None
        obj._ends = ends_a
        obj._base_lines = lines_a
        obj.ptr = obj.lib.ng_batch_opf_create(
            n, m, ng, n_dc, ends_a, buses_a, lines_a, gens_a, dc_e_ptr, dc_p_ptr
        )
        if not obj.ptr:
            raise RuntimeError("ng_batch_opf_create failed")
        weakref.finalize(obj, obj.lib.ng_batch_opf_destroy, obj.ptr)
        return obj

    def symbolic_plan_id(self) -> int:
        """Return the immutable `Arc<SymbolicPlan>` pointer identity shared by all workers."""
        return int(self.lib.ng_batch_opf_plan_id(self.ptr))

    def transformer_start(
        self,
        log_tap: np.ndarray | None = None,
        shift_rad: np.ndarray | None = None,
        slack_bus: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute a transformer/phase-shifter aware `(vm, va)` cold start in original bus order."""
        if log_tap is None:
            if self.grid is None:
                log_tap_a = np.zeros(self.ne, dtype=np.float64)
            else:
                log_tap_a = np.ascontiguousarray(np.log(self.grid.tap_ratio), dtype=np.float64)
        else:
            log_tap_a = np.ascontiguousarray(log_tap, dtype=np.float64)
        if shift_rad is None:
            if self.grid is None:
                shift_a = np.zeros(self.ne, dtype=np.float64)
            else:
                shift_a = _wrap_shift_rad(self.grid.shift_rad)
        else:
            shift_a = _wrap_shift_rad(shift_rad)
        slack_o = int(self.grid.slack_idx[0]) if (slack_bus is None and self.grid is not None) else int(slack_bus or 0)
        weights = np.ascontiguousarray(
            self._base_lines[:, 2] ** 2 + self._base_lines[:, 3] ** 2, dtype=np.float64
        )
        vm_o = np.empty(self.nb, dtype=np.float64)
        va_o = np.empty(self.nb, dtype=np.float64)
        rc = int(
            self.lib.ng_opf_transformer_start_standalone(
                self.nb, self.ne, self._ends, weights, log_tap_a, shift_a, slack_o, vm_o, va_o
            )
        )
        if rc == 0 and np.isfinite(vm_o).all() and np.isfinite(va_o).all() and (vm_o > 0.0).all():
            return vm_o, va_o
        return np.ones(self.nb, dtype=np.float64), np.zeros(self.nb, dtype=np.float64)

    def _normalize_soft(
        self,
        opt: Any,
        default_opt: Any,
        T: int,
        stride: int,
        cols: int,
        name: str,
    ) -> tuple[np.ndarray | None, int]:
        if opt is False:
            return None, 0
        val = default_opt if opt is None else opt
        if val is None:
            return None, 0
        if isinstance(val, (ThermalTcrpConfig, VoltageTcrpConfig, BusPqTcrpConfig)):
            if not val.enabled:
                return None, 0
            if self.grid is None:
                raise ValueError(f"{name} config object requires BatchOpfSolver constructed from Grid")
            arr = val.to_solver_array(self.grid)
            return np.ascontiguousarray(arr, dtype=np.float64), 0
        if isinstance(val, np.ndarray):
            arr = np.ascontiguousarray(val, dtype=np.float64)
            if arr.shape == (stride, cols):
                return arr, 0
            if arr.shape == (T, stride, cols):
                return arr, 1
            raise ValueError(
                f"{name} must have shape ({stride}, {cols}) or ({T}, {stride}, {cols}), got {arr.shape}"
            )
        if isinstance(val, Sequence):
            if len(val) != T:
                raise ValueError(f"{name} sequence length {len(val)} != T={T}")
            if self.grid is None:
                raise ValueError(f"{name} config sequence requires BatchOpfSolver constructed from Grid")
            arr = np.ascontiguousarray(
                np.stack([c.to_solver_array(self.grid) for c in val], axis=0), dtype=np.float64
            )
            return arr, 1
        raise TypeError(f"Unsupported {name} type: {type(val)!r}")

    def solve_batch(
        self,
        loads: np.ndarray,
        *,
        buses: np.ndarray | None = None,
        bus_shunts: np.ndarray | None = None,
        lines: np.ndarray | None = None,
        gens: np.ndarray | None = None,
        gens_already_scaled: bool = True,
        hvdc_params: np.ndarray | None = None,
        thermal_tcrp: ThermalTcrpConfig | Sequence[ThermalTcrpConfig] | np.ndarray | Literal[False] | None = None,
        voltage_tcrp: VoltageTcrpConfig | Sequence[VoltageTcrpConfig] | np.ndarray | Literal[False] | None = None,
        bus_pq_tcrp: BusPqTcrpConfig | Sequence[BusPqTcrpConfig] | np.ndarray | Literal[False] | None = None,
        soft_period_mask: np.ndarray | None = None,
        angle_limits: np.ndarray | Literal[False] | None = None,
        init_bus: np.ndarray | None = None,
        init_gen: np.ndarray | None = None,
        init_thermal: np.ndarray | None = None,
        init_hvdc: np.ndarray | None = None,
        tol: float = 1e-6,
        max_steps: int = 240,
        damping: float = 1e-6,
        push: float = 0.2,
        recovery: bool = False,
        auto_recovery: bool = True,
        num_threads: int = 0,
        deadline_s: float | None = None,
    ) -> dict[str, Any]:
        """Solve `T` periods in parallel via Rayon sharing the solver's single `Arc<SymbolicPlan>`."""
        t0 = perf_counter()
        n, m, ng, n_dc = self.nb, self.ne, self.ng, self.n_dc

        ld = np.asarray(loads, dtype=np.float64)
        if ld.ndim == 3:
            T = int(ld.shape[0])
            if ld.shape[1:] != (n, 2):
                raise ValueError(f"loads must have shape (T, {n}, 2), got {ld.shape}")
            loads_a = np.ascontiguousarray(ld, dtype=np.float64)
        elif ld.ndim == 2 and ld.shape[1] == 2 * n:
            T = int(ld.shape[0])
            loads_a = np.ascontiguousarray(
                np.stack((ld[:, :n], ld[:, n:]), axis=-1), dtype=np.float64
            )
        elif ld.ndim == 2 and ld.shape == (n, 2):
            T = 1
            loads_a = np.ascontiguousarray(ld[None, :, :], dtype=np.float64)
        elif ld.ndim == 1 and ld.size == 2 * n:
            T = 1
            loads_a = np.ascontiguousarray(ld.reshape(2, n).T[None, :, :], dtype=np.float64)
        else:
            raise ValueError(
                f"loads must have shape (T, {n}, 2), (T, {2 * n}), ({n}, 2), or ({2 * n},), got {ld.shape}"
            )

        if T == 0:
            return dict(
                n_periods=0,
                n_converged=0,
                all_ok=True,
                ok=np.zeros(0, dtype=bool),
                iters=np.zeros(0, dtype=np.int32),
                final_err=np.zeros(0, dtype=np.float64),
                bus=np.zeros((0, n, 6), dtype=np.float64),
                gen=np.zeros((0, ng, 4), dtype=np.float64),
                thermal=np.zeros((0, m, 2), dtype=np.float64),
                angle_dual=None,
                hvdc=np.zeros((0, n_dc, 6), dtype=np.float64) if n_dc > 0 else None,
                hvdc_aux=np.zeros((0, n_dc, 8), dtype=np.float64) if n_dc > 0 else None,
                thermal_slacks=None,
                voltage_slacks=None,
                bus_pq_slacks=None,
                bus_p_mismatch=None,
                bus_q_mismatch=None,
                wall_ms=(perf_counter() - t0) * 1000.0,
            )

        buses_a = None
        if buses is not None:
            buses_a = np.ascontiguousarray(buses, dtype=np.float64)
            if buses_a.shape != (T, n, 6):
                raise ValueError(f"buses must have shape ({T}, {n}, 6), got {buses_a.shape}")

        shunts_a = None
        if bus_shunts is not None:
            shunts_a = np.ascontiguousarray(bus_shunts, dtype=np.float64)
            if shunts_a.shape != (T, n, 2):
                raise ValueError(f"bus_shunts must have shape ({T}, {n}, 2), got {shunts_a.shape}")

        lines_a = None
        if lines is not None:
            lines_a = np.ascontiguousarray(lines, dtype=np.float64)
            if lines_a.shape != (T, m, 9):
                raise ValueError(f"lines must have shape ({T}, {m}, 9), got {lines_a.shape}")

        gens_a = None
        if gens is not None:
            gens_a = np.ascontiguousarray(gens, dtype=np.float64)
            if gens_a.shape != (T, ng, 7):
                raise ValueError(f"gens must have shape ({T}, {ng}, 7), got {gens_a.shape}")
            if not gens_already_scaled:
                gens_a = gens_a.copy()
                gens_a[:, :, 5] /= self.cost_scale
                gens_a[:, :, 6] /= self.cost_scale

        hvdc_p_a = None
        if hvdc_params is not None and n_dc > 0:
            hvdc_p_a = np.ascontiguousarray(hvdc_params, dtype=np.float64)
            if hvdc_p_a.shape != (T, n_dc, 12):
                raise ValueError(
                    f"hvdc_params must have shape ({T}, {n_dc}, 12), got {hvdc_p_a.shape}"
                )

        th_soft_a, th_pp = self._normalize_soft(
            thermal_tcrp, self.default_thermal_tcrp, T, m, 3, "thermal_tcrp"
        )
        v_soft_a, v_pp = self._normalize_soft(
            voltage_tcrp, self.default_voltage_tcrp, T, n, 3, "voltage_tcrp"
        )
        pq_soft_a, pq_pp = self._normalize_soft(
            bus_pq_tcrp, self.default_bus_pq_tcrp, T, n, 6, "bus_pq_tcrp"
        )

        mask_a = None
        if soft_period_mask is not None:
            mask_a = np.ascontiguousarray(soft_period_mask, dtype=np.uint8)
            if mask_a.shape != (T,):
                raise ValueError(f"soft_period_mask must have shape ({T},), got {mask_a.shape}")

        ang_a = None
        ang_pp = 0
        if angle_limits is False:
            ang_a = None
        else:
            ang_src = self.bounds if angle_limits is None else angle_limits
            if ang_src is not None:
                raw_ang = np.asarray(ang_src, dtype=np.float64)
                if raw_ang.shape == (m, 2):
                    ang_a = np.zeros((m, 3), dtype=np.float64)
                    ang_a[:, :2] = raw_ang
                    ang_pp = 0
                elif raw_ang.shape == (m, 3):
                    ang_a = np.ascontiguousarray(raw_ang, dtype=np.float64)
                    ang_pp = 0
                elif raw_ang.shape == (T, m, 2):
                    ang_a = np.zeros((T, m, 3), dtype=np.float64)
                    ang_a[:, :, :2] = raw_ang
                    ang_pp = 1
                elif raw_ang.shape == (T, m, 3):
                    ang_a = np.ascontiguousarray(raw_ang, dtype=np.float64)
                    ang_pp = 1
                else:
                    raise ValueError(
                        f"angle_limits must have shape ({m}, 2|3) or ({T}, {m}, 2|3), got {raw_ang.shape}"
                    )

        ib_a = np.ascontiguousarray(init_bus, dtype=np.float64) if init_bus is not None else None
        if ib_a is not None and ib_a.shape != (T, n, 6):
            raise ValueError(f"init_bus must have shape ({T}, {n}, 6), got {ib_a.shape}")
        ig_a = np.ascontiguousarray(init_gen, dtype=np.float64) if init_gen is not None else None
        if ig_a is not None and ig_a.shape != (T, ng, 4):
            raise ValueError(f"init_gen must have shape ({T}, {ng}, 4), got {ig_a.shape}")
        ith_a = np.ascontiguousarray(init_thermal, dtype=np.float64) if init_thermal is not None else None
        if ith_a is not None and ith_a.shape != (T, m, 2):
            raise ValueError(f"init_thermal must have shape ({T}, {m}, 2), got {ith_a.shape}")
        idc_a = (
            np.ascontiguousarray(init_hvdc, dtype=np.float64)
            if (init_hvdc is not None and n_dc > 0)
            else None
        )
        if idc_a is not None and idc_a.shape != (T, n_dc, 6):
            raise ValueError(f"init_hvdc must have shape ({T}, {n_dc}, 6), got {idc_a.shape}")

        out_iters = np.zeros(T, dtype=np.int32)
        out_final_err = np.full(T, np.inf, dtype=np.float64)
        out_bus = np.zeros((T, n, 6), dtype=np.float64)
        out_gen = np.zeros((T, ng, 4), dtype=np.float64)
        out_thermal = np.zeros((T, m, 2), dtype=np.float64)
        out_ang = np.zeros((T, m), dtype=np.float64) if ang_a is not None else None
        out_hvdc = np.zeros((T, n_dc, 6), dtype=np.float64) if n_dc > 0 else None
        out_hvdc_aux = np.zeros((T, n_dc, 8), dtype=np.float64) if n_dc > 0 else None
        out_th_sl = np.zeros((T, m, 4), dtype=np.float64) if th_soft_a is not None else None
        out_v_sl = np.zeros((T, n, 10), dtype=np.float64) if v_soft_a is not None else None
        out_pq_sl = np.zeros((T, n, 16), dtype=np.float64) if pq_soft_a is not None else None

        args = NgBatchOpfSolveArgs(
            n_periods=T,
            max_steps=int(max_steps),
            num_threads=int(num_threads),
            damping=float(damping),
            tol=float(tol),
            push=float(push),
            loads=loads_a.ctypes.data,
            buses=buses_a.ctypes.data if buses_a is not None else 0,
            bus_shunts=shunts_a.ctypes.data if shunts_a is not None else 0,
            lines=lines_a.ctypes.data if lines_a is not None else 0,
            gens=gens_a.ctypes.data if gens_a is not None else 0,
            hvdc_params=hvdc_p_a.ctypes.data if hvdc_p_a is not None else 0,
            soft_thermal=th_soft_a.ctypes.data if th_soft_a is not None else 0,
            soft_voltage=v_soft_a.ctypes.data if v_soft_a is not None else 0,
            soft_bus_pq=pq_soft_a.ctypes.data if pq_soft_a is not None else 0,
            soft_period_mask=mask_a.ctypes.data if mask_a is not None else 0,
            angle_limits=ang_a.ctypes.data if ang_a is not None else 0,
            init_bus=ib_a.ctypes.data if ib_a is not None else 0,
            init_gen=ig_a.ctypes.data if ig_a is not None else 0,
            init_thermal=ith_a.ctypes.data if ith_a is not None else 0,
            init_hvdc=idc_a.ctypes.data if idc_a is not None else 0,
            out_iters=out_iters.ctypes.data,
            out_bus=out_bus.ctypes.data,
            out_gen=out_gen.ctypes.data,
            out_thermal=out_thermal.ctypes.data,
            out_angle_dual=out_ang.ctypes.data if out_ang is not None else 0,
            out_hvdc=out_hvdc.ctypes.data if out_hvdc is not None else 0,
            out_hvdc_aux=out_hvdc_aux.ctypes.data if out_hvdc_aux is not None else 0,
            out_thermal_slacks=out_th_sl.ctypes.data if out_th_sl is not None else 0,
            out_voltage_slacks=out_v_sl.ctypes.data if out_v_sl is not None else 0,
            out_bus_pq_slacks=out_pq_sl.ctypes.data if out_pq_sl is not None else 0,
            recovery=1 if recovery else 0,
            auto_recovery=1 if auto_recovery else 0,
            soft_thermal_per_period=th_pp,
            soft_voltage_per_period=v_pp,
            soft_bus_pq_per_period=pq_pp,
            angle_per_period=ang_pp,
            out_final_err=out_final_err.ctypes.data,
            deadline_s=float(deadline_s) if (deadline_s is not None and deadline_s > 0.0) else 0.0,
        )
        n_conv = int(self.lib.ng_batch_opf_solve(self.ptr, ct.byref(args)))
        if n_conv < 0:
            raise RuntimeError(f"ng_batch_opf_solve failed: rc={n_conv}")

        p_mis = (
            (out_pq_sl[:, :, 0] + out_pq_sl[:, :, 1] - out_pq_sl[:, :, 2] - out_pq_sl[:, :, 3]).copy()
            if out_pq_sl is not None
            else None
        )
        q_mis = (
            (out_pq_sl[:, :, 8] + out_pq_sl[:, :, 9] - out_pq_sl[:, :, 10] - out_pq_sl[:, :, 11]).copy()
            if out_pq_sl is not None
            else None
        )
        return dict(
            n_periods=T,
            n_converged=n_conv,
            all_ok=bool(n_conv == T),
            ok=(out_iters >= 0),
            iters=out_iters,
            final_err=out_final_err,
            bus=out_bus,
            gen=out_gen,
            thermal=out_thermal,
            angle_dual=out_ang,
            hvdc=out_hvdc,
            hvdc_aux=out_hvdc_aux,
            thermal_slacks=out_th_sl,
            voltage_slacks=out_v_sl,
            bus_pq_slacks=out_pq_sl,
            bus_p_mismatch=p_mis,
            bus_q_mismatch=q_mis,
            wall_ms=(perf_counter() - t0) * 1000.0,
        )

    def unpack_point(
        self,
        res: dict[str, Any],
        t: int,
        *,
        rated_mask: np.ndarray | None = None,
    ) -> OpfPoint:
        """Extract period `t` from a `solve_batch` result into an `OpfPoint` for `audit_ac_opf`."""
        b = res["bus"][t]
        g_arr = res["gen"][t]
        th = res["thermal"][t]
        ang = res["angle_dual"][t] if res["angle_dual"] is not None else np.zeros(self.ne, dtype=np.float64)
        if rated_mask is None:
            if self.grid is not None:
                rated = self.grid.has_rate_mask
            else:
                rsq = self._base_lines[:, 8]
                rated = np.isfinite(rsq) & (rsq > 0.0)
        else:
            rated = np.asarray(rated_mask, dtype=bool)
        return OpfPoint._from_solver_tables(b, g_arr, th, rated, ang)


# ============================================================================
# 2. Zero-Rebuild Batched SIMD N-1 Contingency Engine
# ============================================================================


class BatchN1Solver:
    """Zero-rebuild Batched SIMD N-1 AC-OPF engine sharing a single N-0 `Arc<SymbolicPlan>`."""

    MODE_SCALAR = 0
    MODE_SIMD4 = 1
    MODE_SIMD8 = 2
    MODE_AUTO = 3
    METHOD_PIVOTED_RETRY = 7

    def __init__(
        self,
        grid: Grid,
        bounds: np.ndarray,
        *,
        n_threads: int = 8,
        alloc_simd4: bool = True,
        alloc_simd8: bool = True,
    ):
        self.grid = grid
        self.bounds = np.ascontiguousarray(bounds, dtype=np.float64)
        self.lib = get_library()
        n, m, ng = grid.nb, grid.ne, grid.ng
        self.n, self.m, self.ng = n, m, ng
        self.n_threads = int(n_threads)

        edges = np.ascontiguousarray(np.column_stack((grid.f_idx, grid.t_idx)), dtype=np.uintp)
        rank = np.empty(n, dtype=np.uintp)
        self.lib.ng_order(n, m, edges, rank)
        self.rank = rank
        self.order = np.argsort(rank)

        ends_r = np.ascontiguousarray(np.column_stack((rank[grid.f_idx], rank[grid.t_idx])), dtype=np.uintp)
        amin = np.where(grid.non_slack_mask, -np.inf, 0.0)
        amax = np.where(grid.non_slack_mask, np.inf, 0.0)
        buses_r = np.ascontiguousarray(
            np.column_stack((grid.gs_pu, grid.bs_pu, grid.vm_min, grid.vm_max, amin, amax))[self.order],
            dtype=np.float64,
        )
        lines = np.ascontiguousarray(
            np.column_stack(
                (
                    grid.Gff, grid.Bff, grid.Gft, grid.Bft, grid.Gtt, grid.Btt, grid.Gtf, grid.Btf,
                    np.where(grid.has_rate_mask, grid.rate_a_sq, np.inf),
                )
            ),
            dtype=np.float64,
        )
        gens = np.ascontiguousarray(
            np.column_stack(
                (
                    rank[grid.gen_bus_idx],
                    grid.pg_min,
                    grid.pg_max,
                    grid.qg_min,
                    grid.qg_max,
                    grid.c2 / grid.cost_scale,
                    grid.c1 / grid.cost_scale,
                )
            ),
            dtype=np.float64,
        )
        log_tap = np.ascontiguousarray(np.log(grid.tap_ratio), dtype=np.float64)
        shift_rad = _wrap_shift_rad(grid.shift_rad)
        shifted = int(float(np.abs(shift_rad).max()) > 0.1)
        slack_r = int(rank[int(grid.slack_idx.item())])

        self.model_ptr = self.lib.ng_batch_create(
            n, m, ng, ends_r, buses_r, lines, gens, self.bounds, log_tap, shift_rad, slack_r, shifted
        )
        if not self.model_ptr:
            raise RuntimeError("ng_batch_create failed")
        self.exec_ptr = self.lib.ng_batch_exec_create(
            self.model_ptr, self.n_threads, int(alloc_simd4), int(alloc_simd8)
        )
        if not self.exec_ptr:
            self.lib.ng_batch_destroy(self.model_ptr)
            raise RuntimeError("ng_batch_exec_create failed")
        weakref.finalize(self, self._cleanup, self.lib, self.exec_ptr, self.model_ptr)

    @staticmethod
    def _cleanup(lib, exec_ptr, model_ptr):
        if exec_ptr:
            lib.ng_batch_exec_destroy(exec_ptr)
        if model_ptr:
            lib.ng_batch_destroy(model_ptr)

    def stats(self) -> dict[str, int]:
        tb, nsn, md, mw = ct.c_size_t(), ct.c_size_t(), ct.c_size_t(), ct.c_size_t()
        self.lib.ng_batch_stats(self.model_ptr, ct.byref(tb), ct.byref(nsn), ct.byref(md), ct.byref(mw))
        return dict(
            total_blocks=int(tb.value),
            n_supernodes=int(nsn.value),
            max_deg=int(md.value),
            max_sn_w=int(mw.value),
        )

    def solve_base(self, demand: np.ndarray) -> dict[str, Any]:
        t0 = perf_counter()
        n, m, ng = self.n, self.m, self.ng
        load_r = np.ascontiguousarray(demand.reshape(2, n).T[self.order], dtype=np.float64)
        out_bus = np.zeros((n, 6), dtype=np.float64)
        out_gen = np.zeros((ng, 4), dtype=np.float64)
        out_th = np.zeros((m, 2), dtype=np.float64)
        out_ang = np.zeros(m, dtype=np.float64)
        iters = ct.c_int32(0)
        kkt = ct.c_double(0.0)
        rc = int(
            self.lib.ng_batch_solve_base(
                self.model_ptr,
                self.exec_ptr,
                load_r,
                out_bus.ctypes.data,
                out_gen.ctypes.data,
                out_th.ctypes.data,
                out_ang.ctypes.data,
                ct.byref(iters),
                ct.byref(kkt),
            )
        )
        return dict(
            ok=(rc == 1),
            iters=int(iters.value),
            kkt=float(kkt.value),
            wall_ms=(perf_counter() - t0) * 1000.0,
            bus_ranked=out_bus,
            gen=out_gen,
            thermal=out_th,
            angle=out_ang,
        )

    def solve_n1(
        self,
        demand: np.ndarray,
        base: dict[str, Any],
        cuts: np.ndarray | list[int],
        *,
        mode: int = MODE_AUTO,
        n_threads: int | None = None,
        return_solutions: bool = True,
    ) -> dict[str, Any]:
        t0 = perf_counter()
        n, m, ng = self.n, self.m, self.ng
        cuts_arr = np.ascontiguousarray(cuts, dtype=np.uintp)
        k_cont = int(cuts_arr.size)
        load_r = np.ascontiguousarray(demand.reshape(2, n).T[self.order], dtype=np.float64)
        out_ok = np.zeros(k_cont, dtype=np.uint8)
        out_meth = np.zeros(k_cont, dtype=np.uint8)
        out_it = np.zeros(k_cont, dtype=np.int32)
        out_kkt = np.full(k_cont, np.inf, dtype=np.float64)

        if return_solutions:
            out_bus = np.zeros((k_cont, n, 6), dtype=np.float64)
            out_gen = np.zeros((k_cont, ng, 4), dtype=np.float64)
            out_th = np.zeros((k_cont, m, 2), dtype=np.float64)
            out_ang = np.zeros((k_cont, m), dtype=np.float64)
        else:
            out_bus = out_gen = out_th = out_ang = None

        nt = self.n_threads if n_threads is None else int(n_threads)
        rc = int(
            self.lib.ng_batch_solve_n1(
                self.model_ptr,
                self.exec_ptr,
                load_r,
                base["bus_ranked"].ctypes.data,
                base["gen"].ctypes.data,
                base["thermal"].ctypes.data,
                base["angle"].ctypes.data,
                cuts_arr,
                k_cont,
                nt,
                int(mode),
                out_ok.ctypes.data,
                out_meth.ctypes.data,
                out_it.ctypes.data,
                out_kkt.ctypes.data,
                out_bus.ctypes.data if out_bus is not None else 0,
                out_gen.ctypes.data if out_gen is not None else 0,
                out_th.ctypes.data if out_th is not None else 0,
                out_ang.ctypes.data if out_ang is not None else 0,
            )
        )
        if rc < 0:
            raise RuntimeError(f"ng_batch_solve_n1 failed: rc={rc}")
        return dict(
            n_converged=int(out_ok.sum()),
            k_cont=k_cont,
            ok=out_ok.astype(bool),
            method=out_meth,
            iters=out_it,
            kkt=out_kkt,
            wall_ms=(perf_counter() - t0) * 1000.0,
            bus_ranked=out_bus,
            gen=out_gen,
            thermal=out_th,
            angle=out_ang,
        )

    def unpack_contingency_point(
        self,
        res: dict[str, Any],
        idx: int,
        cut: int,
    ) -> tuple[Grid, np.ndarray, OpfPoint]:
        """Build subgrid `(grid_c, bounds_c, OpfPoint)` for contingency `idx` (`cut`) for independent audit."""
        g = self.grid
        keep = np.ones(g.ne, dtype=bool)
        keep[cut] = False
        g_c = Grid(
            name=f"{g.name}_cut{cut}",
            nb=g.nb,
            ng=g.ng,
            ne=g.ne - 1,
            base_mva=g.base_mva,
            cost_scale=g.cost_scale,
            slack_idx=g.slack_idx.copy(),
            non_slack_mask=g.non_slack_mask.copy(),
            gen_bus_idx=g.gen_bus_idx.copy(),
            f_idx=g.f_idx[keep].copy(),
            t_idx=g.t_idx[keep].copy(),
            r_pu=g.r_pu[keep].copy(),
            x_pu=g.x_pu[keep].copy(),
            b_pu=g.b_pu[keep].copy(),
            tap_ratio=g.tap_ratio[keep].copy(),
            shift_rad=g.shift_rad[keep].copy(),
            rate_a=g.rate_a[keep].copy(),
            rate_a_sq=g.rate_a_sq[keep].copy(),
            has_rate_mask=g.has_rate_mask[keep].copy(),
            gs_pu=g.gs_pu.copy(),
            bs_pu=g.bs_pu.copy(),
            vm_min=g.vm_min.copy(),
            vm_max=g.vm_max.copy(),
            pg_min=g.pg_min.copy(),
            pg_max=g.pg_max.copy(),
            qg_min=g.qg_min.copy(),
            qg_max=g.qg_max.copy(),
            free_pg_mask=g.free_pg_mask.copy(),
            free_qg_mask=g.free_qg_mask.copy(),
            c2=g.c2.copy(),
            c1=g.c1.copy(),
            c0=g.c0.copy(),
            Gff=g.Gff[keep].copy(),
            Bff=g.Bff[keep].copy(),
            Gft=g.Gft[keep].copy(),
            Bft=g.Bft[keep].copy(),
            Gtf=g.Gtf[keep].copy(),
            Btf=g.Btf[keep].copy(),
            Gtt=g.Gtt[keep].copy(),
            Btt=g.Btt[keep].copy(),
        )
        b_c = self.bounds[keep].copy()
        pt = OpfPoint._from_solver_tables(
            res["bus_ranked"][idx][self.rank],
            res["gen"][idx],
            res["thermal"][idx],
            g.has_rate_mask & keep,
            np.delete(res["angle"][idx], cut),
        )
        return g_c, b_c, pt


# ============================================================================
# 2B. Parallel Sparse DC-LODF Contingency Screener (`native-grid-scopf::lodf`)
# ============================================================================


def _prepare_lodf_screen_arrays(
    n_branches: int,
    f_base: np.ndarray,
    q_base: np.ndarray | None,
    s_max_ctg: np.ndarray,
    dt: np.ndarray | Sequence[float] | float,
    period_major: bool,
) -> tuple[int, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    fb = np.asarray(f_base, dtype=np.float64)
    if fb.ndim == 1:
        if fb.size != n_branches:
            raise ValueError(f"1D f_base must have length {n_branches}, got {fb.size}")
        T = 1
        fb_bm = np.ascontiguousarray(fb.reshape(n_branches, 1), dtype=np.float64)
    elif fb.ndim == 2:
        if period_major:
            if fb.shape[1] != n_branches:
                raise ValueError(f"period_major f_base must have shape (T, {n_branches}), got {fb.shape}")
            T = int(fb.shape[0])
            fb_bm = np.ascontiguousarray(fb.T, dtype=np.float64)
        else:
            if fb.shape[0] != n_branches:
                raise ValueError(f"f_base must have shape ({n_branches}, T), got {fb.shape}")
            T = int(fb.shape[1])
            fb_bm = np.ascontiguousarray(fb, dtype=np.float64)
    else:
        raise ValueError(f"f_base must be 1D or 2D, got ndim={fb.ndim}")

    qb_bm = None
    if q_base is not None:
        qb = np.asarray(q_base, dtype=np.float64)
        if qb.ndim == 1:
            if T != 1 or qb.size != n_branches:
                raise ValueError(f"q_base shape {qb.shape} incompatible with E={n_branches}, T={T}")
            qb_bm = np.ascontiguousarray(qb.reshape(n_branches, 1), dtype=np.float64)
        elif qb.ndim == 2:
            if period_major:
                if qb.shape != (T, n_branches):
                    raise ValueError(f"period_major q_base must have shape ({T}, {n_branches}), got {qb.shape}")
                qb_bm = np.ascontiguousarray(qb.T, dtype=np.float64)
            else:
                if qb.shape != (n_branches, T):
                    raise ValueError(f"q_base must have shape ({n_branches}, {T}), got {qb.shape}")
                qb_bm = np.ascontiguousarray(qb, dtype=np.float64)
        else:
            raise ValueError(f"q_base must be 1D or 2D, got ndim={qb.ndim}")

    smax = np.ascontiguousarray(s_max_ctg, dtype=np.float64)
    if smax.shape != (n_branches,):
        raise ValueError(f"s_max_ctg must have shape ({n_branches},), got {smax.shape}")

    if np.ndim(dt) == 0:
        dt_arr = np.full(T, float(dt), dtype=np.float64)
    else:
        dt_arr = np.ascontiguousarray(dt, dtype=np.float64)
        if dt_arr.shape != (T,):
            raise ValueError(f"dt must have shape ({T},), got {dt_arr.shape}")
    return T, fb_bm, qb_bm, smax, dt_arr


def _unpack_lodf_screen_result(
    T: int,
    K: int,
    ctg_status: np.ndarray,
    max_ov: np.ndarray,
    sum_ov: np.ndarray,
    pen_cost: np.ndarray,
    p_worst: np.ndarray,
    p_avg: np.ndarray,
    viols_buf: np.ndarray | None,
    summary: NgLodfScreenSummary,
    wall_ms: float,
) -> dict[str, Any]:
    nv = int(summary.n_violations)
    top_tuples: list[tuple[int, int, int, int, float, float]] = []
    top_detail: list[dict[str, Any]] = []
    if viols_buf is not None and nv > 0:
        sl = viols_buf[:nv]
        for row in sl:
            p = int(row["period"])
            k = int(row["contingency_idx"])
            ob = int(row["out_branch"])
            mb = int(row["monitored_branch_idx"])
            lv = float(row["lodf_val"])
            ov = float(row["overload"])
            top_tuples.append((p, k, ob, mb, lv, ov))
            top_detail.append(
                dict(
                    period=p,
                    contingency_idx=k,
                    out_branch=ob,
                    monitored_branch_idx=mb,
                    lodf_val=lv,
                    overload=ov,
                    p_post=float(row["p_post"]),
                    s_post=float(row["s_post"]),
                    s_eff_ctg=float(row["s_eff_ctg"]),
                )
            )
    return dict(
        n_periods=T,
        n_contingencies=K,
        ctg_status=ctg_status,
        n_islanding=int(summary.n_islanding),
        max_overload=max_ov,
        sum_overload=sum_ov,
        penalty_cost=pen_cost,
        global_max_overload=float(summary.global_max_overload),
        period_worst_penalty=p_worst,
        period_avg_penalty=p_avg,
        total_worst_penalty=float(summary.total_worst_penalty),
        total_avg_penalty=float(summary.total_avg_penalty),
        total_c3_penalty=float(summary.total_c3_penalty),
        top_violations=top_tuples,
        top_violations_detail=top_detail,
        wall_ms=wall_ms,
    )


class SparseLodfMatrix:
    """Cached sparse CSC LODF matrix for fast repeated multi-period N-1 rescreening."""

    def __init__(self, ptr: int, n_branches: int, n_contingencies: int):
        self.lib = get_library()
        self.ptr = ptr
        self.n_branches = int(n_branches)
        self.n_contingencies = int(n_contingencies)
        weakref.finalize(self, self.lib.ng_sparse_lodf_destroy, self.ptr)

    def stats(self) -> dict[str, int]:
        out = np.zeros(3, dtype=np.uintp)
        rc = int(self.lib.ng_sparse_lodf_stats(self.ptr, out))
        if rc != 0:
            raise RuntimeError(f"ng_sparse_lodf_stats failed: rc={rc}")
        return dict(
            n_branches=int(out[0]),
            n_contingencies=int(out[1]),
            nnz=int(out[2]),
        )

    def screen_multi_period(
        self,
        f_base: np.ndarray,
        *,
        q_base: np.ndarray | None = None,
        s_max_ctg: np.ndarray,
        c_s: float = 1.0,
        dt: np.ndarray | Sequence[float] | float = 1.0,
        top_m: int = 64,
        cut_tol: float = 1e-9,
        min_cut_lodf: float = 0.0,
        num_threads: int = 0,
        period_major: bool = False,
    ) -> dict[str, Any]:
        """Re-screen multi-period flows using cached sparse LODF columns in parallel."""
        t0 = perf_counter()
        T, fb_bm, qb_bm, smax, dt_arr = _prepare_lodf_screen_arrays(
            self.n_branches, f_base, q_base, s_max_ctg, dt, period_major
        )
        K = self.n_contingencies
        top_m_i = max(0, int(top_m))
        ctg_status = np.zeros(K, dtype=np.uint8)
        max_ov = np.zeros((T, K), dtype=np.float64)
        sum_ov = np.zeros((T, K), dtype=np.float64)
        pen_cost = np.zeros((T, K), dtype=np.float64)
        p_worst = np.zeros(T, dtype=np.float64)
        p_avg = np.zeros(T, dtype=np.float64)
        viols_buf = np.zeros(top_m_i, dtype=LODF_VIOLATION_DTYPE) if top_m_i > 0 else None
        summary = NgLodfScreenSummary()

        args = NgLodfScreenArgs(
            contingencies=0,
            n_contingencies=K,
            n_periods=T,
            f_base=fb_bm.ctypes.data if fb_bm.size > 0 else 0,
            q_base=qb_bm.ctypes.data if (qb_bm is not None and qb_bm.size > 0) else 0,
            s_max_ctg=smax.ctypes.data if smax.size > 0 else 0,
            c_s=float(c_s),
            dt=dt_arr.ctypes.data if dt_arr.size > 0 else 0,
            top_m=top_m_i,
            cut_tol=float(cut_tol),
            min_cut_lodf=float(min_cut_lodf),
            num_threads=int(num_threads),
            out_ctg_status=ctg_status.ctypes.data if K > 0 else 0,
            out_max_overload=max_ov.ctypes.data if (T * K) > 0 else 0,
            out_sum_overload=sum_ov.ctypes.data if (T * K) > 0 else 0,
            out_penalty_cost=pen_cost.ctypes.data if (T * K) > 0 else 0,
            out_period_worst_penalty=p_worst.ctypes.data if T > 0 else 0,
            out_period_avg_penalty=p_avg.ctypes.data if T > 0 else 0,
            out_violations=viols_buf.ctypes.data if viols_buf is not None else 0,
            out_summary=ct.addressof(summary),
        )
        rc = int(self.lib.ng_sparse_lodf_screen_multi_period(self.ptr, ct.byref(args)))
        if rc != 0:
            raise RuntimeError(f"ng_sparse_lodf_screen_multi_period failed: rc={rc}")
        return _unpack_lodf_screen_result(
            T, K, ctg_status, max_ov, sum_ov, pen_cost, p_worst, p_avg,
            viols_buf, summary, (perf_counter() - t0) * 1000.0,
        )


class DcLodfScreener:
    """Parallel sparse DC-B-matrix + LODF/PTDF N-1 contingency screener (`native-grid-scopf::lodf`).

    Factors the exact per-component grounded sparse DC susceptance matrix `B` ONCE,
    then screens arbitrary multi-period `(K x E x T)` contingencies in parallel with
    zero `E x K` dense allocation and exact C3 apparent-flow penalties + Top-M lazy UC cuts.
    """

    STATUS_ACTIVE = 0
    STATUS_ISLANDING = 1
    STATUS_OFFLINE = 2

    def __init__(
        self,
        n_buses: int,
        f_idx: np.ndarray,
        t_idx: np.ndarray,
        branch_b: np.ndarray,
        *,
        branch_active: np.ndarray | None = None,
        ref_bus: int | None = None,
        from_series_b_sr: bool = False,
        island_tol: float = 1e-7,
    ):
        self.lib = get_library()
        self.n_buses = int(n_buses)
        f_a = np.asarray(f_idx, dtype=np.uintp)
        t_a = np.asarray(t_idx, dtype=np.uintp)
        b_a = np.ascontiguousarray(branch_b, dtype=np.float64)
        self.n_branches = int(b_a.size)
        if f_a.size != self.n_branches or t_a.size != self.n_branches:
            raise ValueError("f_idx, t_idx, branch_b length mismatch")
        ends = np.ascontiguousarray(np.column_stack((f_a, t_a)), dtype=np.uintp)
        act_a = (
            np.ascontiguousarray(branch_active, dtype=np.uint8)
            if branch_active is not None
            else None
        )
        if act_a is not None and act_a.size != self.n_branches:
            raise ValueError("branch_active length mismatch")
        self.ptr = self.lib.ng_lodf_create(
            self.n_buses,
            self.n_branches,
            ends.ctypes.data if self.n_branches > 0 else 0,
            b_a.ctypes.data if self.n_branches > 0 else 0,
            act_a.ctypes.data if act_a is not None else 0,
            1 if ref_bus is not None else 0,
            int(ref_bus) if ref_bus is not None else 0,
            1 if from_series_b_sr else 0,
            float(island_tol),
        )
        if not self.ptr:
            raise RuntimeError("ng_lodf_create failed")
        weakref.finalize(self, self.lib.ng_lodf_destroy, self.ptr)

    @classmethod
    def from_grid(
        cls,
        grid: Grid,
        *,
        ref_bus: int | None = None,
        island_tol: float = 1e-7,
    ) -> "DcLodfScreener":
        """Build `DcLodfScreener` from a `Grid` using `b_e = x / (r^2 + x^2)` (or `-Bft` convention)."""
        z2 = grid.r_pu**2 + grid.x_pu**2
        b_dc = np.where(z2 > 0.0, grid.x_pu / z2, 0.0)
        rb = int(grid.slack_idx[0]) if (ref_bus is None and grid.slack_idx.size > 0) else ref_bus
        return cls(grid.nb, grid.f_idx, grid.t_idx, b_dc, ref_bus=rb, island_tol=island_tol)

    def stats(self) -> dict[str, int]:
        out = np.zeros(4, dtype=np.uintp)
        rc = int(self.lib.ng_lodf_stats(self.ptr, out))
        if rc != 0:
            raise RuntimeError(f"ng_lodf_stats failed: rc={rc}")
        return dict(
            n_buses=int(out[0]),
            n_branches=int(out[1]),
            n_components=int(out[2]),
            factor_nnz=int(out[3]),
        )

    def bridges(self) -> np.ndarray:
        out = np.zeros(self.n_branches, dtype=np.uint8)
        rc = int(self.lib.ng_lodf_is_bridge_all(self.ptr, out.ctypes.data if self.n_branches > 0 else 0))
        if rc != 0:
            raise RuntimeError(f"ng_lodf_is_bridge_all failed: rc={rc}")
        return out.astype(bool)

    def all_branch_leverage(self, *, by_solve: bool = False) -> dict[str, np.ndarray]:
        """Grounded transfer reactance, leverage, denominator and status in branch order.

        A native-hsl build obtains the inverse entries in one pass. The
        reference path solves once per active non-bridge branch.
        """
        if not hasattr(self.lib, "ng_lodf_leverage"):
            raise RuntimeError("the loaded library lacks all-branch leverage support")
        status = np.empty(self.n_branches, dtype=np.uint8)
        x_kk = np.empty(self.n_branches)
        leverage, denom = np.empty_like(x_kk), np.empty_like(x_kk)
        rc = self.lib.ng_lodf_leverage(
            self.ptr, self.n_branches, bool(by_solve), status.ctypes.data, x_kk.ctypes.data,
            leverage.ctypes.data, denom.ctypes.data,
        )
        if rc:
            raise RuntimeError(f"all-branch leverage failed ({rc})")
        return dict(status=status, x_kk=x_kk, leverage=leverage, denom=denom)

    def solve_dc_flows(
        self,
        bus_p_inj: np.ndarray,
        branch_phi: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        pinj = np.ascontiguousarray(bus_p_inj, dtype=np.float64)
        if pinj.shape != (self.n_buses,):
            raise ValueError(f"bus_p_inj must have shape ({self.n_buses},), got {pinj.shape}")
        phi = np.ascontiguousarray(branch_phi, dtype=np.float64) if branch_phi is not None else None
        if phi is not None and phi.shape != (self.n_branches,):
            raise ValueError(f"branch_phi must have shape ({self.n_branches},), got {phi.shape}")
        theta = np.zeros(self.n_buses, dtype=np.float64)
        flows = np.zeros(self.n_branches, dtype=np.float64)
        rc = int(
            self.lib.ng_lodf_solve_dc_flows(
                self.ptr,
                pinj,
                phi.ctypes.data if phi is not None else 0,
                theta,
                flows.ctypes.data if self.n_branches > 0 else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"ng_lodf_solve_dc_flows failed: rc={rc}")
        return theta, flows

    def compute_ptdf_transfer(self, from_bus: int, to_bus: int) -> np.ndarray:
        out = np.zeros(self.n_branches, dtype=np.float64)
        rc = int(
            self.lib.ng_lodf_ptdf_transfer(
                self.ptr, int(from_bus), int(to_bus), out.ctypes.data if self.n_branches > 0 else 0
            )
        )
        if rc != 0:
            raise RuntimeError(f"ng_lodf_ptdf_transfer failed: rc={rc}")
        return out

    def compute_lodf_column(self, out_branch: int) -> dict[str, Any]:
        st = ct.c_uint8(0)
        x_kk = ct.c_double(0.0)
        denom = ct.c_double(0.0)
        vals = np.zeros(self.n_branches, dtype=np.float64)
        rc = int(
            self.lib.ng_lodf_column(
                self.ptr,
                int(out_branch),
                ct.byref(st),
                ct.byref(x_kk),
                ct.byref(denom),
                vals.ctypes.data if self.n_branches > 0 else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"ng_lodf_column failed: rc={rc}")
        return dict(
            out_branch=int(out_branch),
            status=int(st.value),
            x_kk=float(x_kk.value),
            denom=float(denom.value),
            values=vals,
        )

    def screen_multi_period(
        self,
        contingencies: np.ndarray | Sequence[int],
        f_base: np.ndarray,
        *,
        q_base: np.ndarray | None = None,
        s_max_ctg: np.ndarray,
        c_s: float = 1.0,
        dt: np.ndarray | Sequence[float] | float = 1.0,
        top_m: int = 64,
        cut_tol: float = 1e-9,
        min_cut_lodf: float = 0.0,
        num_threads: int = 0,
        period_major: bool = False,
    ) -> dict[str, Any]:
        """Exact parallel streaming N-1 DC-LODF screening across `K x E x T`.

        Returns exact C3 penalties and deterministic `top_violations` tuples:
        `(period, ctg_idx, out_branch, mon_branch, lodf, overload)`.
        """
        t0 = perf_counter()
        ctgs = np.ascontiguousarray(contingencies, dtype=np.uintp)
        K = int(ctgs.size)
        T, fb_bm, qb_bm, smax, dt_arr = _prepare_lodf_screen_arrays(
            self.n_branches, f_base, q_base, s_max_ctg, dt, period_major
        )
        top_m_i = max(0, int(top_m))
        ctg_status = np.zeros(K, dtype=np.uint8)
        max_ov = np.zeros((T, K), dtype=np.float64)
        sum_ov = np.zeros((T, K), dtype=np.float64)
        pen_cost = np.zeros((T, K), dtype=np.float64)
        p_worst = np.zeros(T, dtype=np.float64)
        p_avg = np.zeros(T, dtype=np.float64)
        viols_buf = np.zeros(top_m_i, dtype=LODF_VIOLATION_DTYPE) if top_m_i > 0 else None
        summary = NgLodfScreenSummary()

        args = NgLodfScreenArgs(
            contingencies=ctgs.ctypes.data if K > 0 else 0,
            n_contingencies=K,
            n_periods=T,
            f_base=fb_bm.ctypes.data if fb_bm.size > 0 else 0,
            q_base=qb_bm.ctypes.data if (qb_bm is not None and qb_bm.size > 0) else 0,
            s_max_ctg=smax.ctypes.data if smax.size > 0 else 0,
            c_s=float(c_s),
            dt=dt_arr.ctypes.data if dt_arr.size > 0 else 0,
            top_m=top_m_i,
            cut_tol=float(cut_tol),
            min_cut_lodf=float(min_cut_lodf),
            num_threads=int(num_threads),
            out_ctg_status=ctg_status.ctypes.data if K > 0 else 0,
            out_max_overload=max_ov.ctypes.data if (T * K) > 0 else 0,
            out_sum_overload=sum_ov.ctypes.data if (T * K) > 0 else 0,
            out_penalty_cost=pen_cost.ctypes.data if (T * K) > 0 else 0,
            out_period_worst_penalty=p_worst.ctypes.data if T > 0 else 0,
            out_period_avg_penalty=p_avg.ctypes.data if T > 0 else 0,
            out_violations=viols_buf.ctypes.data if viols_buf is not None else 0,
            out_summary=ct.addressof(summary),
        )
        rc = int(self.lib.ng_lodf_screen_multi_period(self.ptr, ct.byref(args)))
        if rc != 0:
            raise RuntimeError(f"ng_lodf_screen_multi_period failed: rc={rc}")
        return _unpack_lodf_screen_result(
            T, K, ctg_status, max_ov, sum_ov, pen_cost, p_worst, p_avg,
            viols_buf, summary, (perf_counter() - t0) * 1000.0,
        )

    def build_sparse_lodf(
        self,
        contingencies: np.ndarray | Sequence[int],
        *,
        lodf_drop_tol: float = 1e-4,
        num_threads: int = 0,
    ) -> SparseLodfMatrix:
        """Build a cached `SparseLodfMatrix` for repeated iterative UC-MILP re-screening."""
        ctgs = np.ascontiguousarray(contingencies, dtype=np.uintp)
        K = int(ctgs.size)
        ptr = self.lib.ng_lodf_build_sparse(
            self.ptr,
            ctgs.ctypes.data if K > 0 else 0,
            K,
            float(lodf_drop_tol),
            int(num_threads),
        )
        if not ptr:
            raise RuntimeError("ng_lodf_build_sparse failed")
        return SparseLodfMatrix(ptr, self.n_branches, K)


# ============================================================================
# 3. Coupled Block-Arrowhead Schur AC-SCOPF
# ============================================================================


def make_scopf_coupling(
    grid: Grid,
    mode: Literal["preventive", "corrective"] = "preventive",
    ramp_frac: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    slack = int(grid.slack_idx[0])
    free_pg = np.flatnonzero(grid.free_pg_mask)
    if mode == "preventive":
        cpl_gens = np.array([g for g in free_pg if int(grid.gen_bus_idx[g]) != slack], dtype=np.uintp)
        cpl_deltas = np.zeros(len(cpl_gens), dtype=np.float64)
    elif mode == "corrective":
        cpl_gens = np.asarray(free_pg, dtype=np.uintp)
        cpl_deltas = np.ascontiguousarray(ramp_frac * (grid.pg_max[cpl_gens] - grid.pg_min[cpl_gens]), dtype=np.float64)
    else:
        raise ValueError(f"Unknown SCOPF mode: {mode!r}")
    return np.ascontiguousarray(cpl_gens, dtype=np.uintp), np.ascontiguousarray(cpl_deltas, dtype=np.float64)


def verify_scopf_kkt(
    grid: Grid,
    bounds: np.ndarray,
    demand: np.ndarray,
    outages: list[int],
    cpl_gens: np.ndarray,
    cpl_deltas: np.ndarray,
    sol: dict[str, Any],
    *,
    emerg_mult: float = 1.0,
) -> dict[str, Any]:
    """Independent float64 complex-polar coupled AC-SCOPF KKT verifier."""
    nb, ng, ne = grid.nb, grid.ng, grid.ne
    k_cont = len(outages)
    n_scen = k_cont + 1
    nc = len(cpl_gens)
    cpl_gens_i = np.asarray(cpl_gens, dtype=np.int64)
    cpl_deltas_f = np.asarray(cpl_deltas, dtype=np.float64)
    slack = int(grid.slack_idx[0])

    x = sol["x"]
    lam_p = sol["lam_p"]
    lam_q = sol["lam_q"]
    lam_x = sol["lam_x"]
    mu_th = sol["mu_th"]
    gamma_ang = sol["gamma_ang"]
    pi_cpl = sol["pi_cpl"]

    if not all(np.isfinite(a).all() for a in (x, lam_p, lam_q, lam_x, pi_cpl)):
        return dict(ok=False, kkt=float("inf"), error="nonfinite")

    def sums(idx_arr, w):
        return np.bincount(idx_arr, w, minlength=nb)

    amin = np.where(grid.non_slack_mask, -np.inf, 0.0)
    amax = np.where(grid.non_slack_mask, np.inf, 0.0)
    lo_base = np.r_[grid.vm_min, amin, grid.pg_min, grid.qg_min]
    hi_base = np.r_[grid.vm_max, amax, grid.pg_max, grid.qg_max]
    free = (hi_base - lo_base) > 1e-9
    free_hi = free & np.isfinite(hi_base)
    free_lo = free & np.isfinite(lo_base)
    free_unb_hi = free & ~np.isfinite(hi_base)
    free_unb_lo = free & ~np.isfinite(lo_base)

    max_pf = max_stat = max_fb_box = max_fb_th = max_fb_ang = 0.0
    max_cpl_viol = max_fb_cpl = max_ineq = max_dual_neg = 0.0
    pg0 = x[0, 2 * nb : 2 * nb + ng]

    for k in range(n_scen):
        drop_e = -1 if k == 0 else int(outages[k - 1])
        mask = np.ones(ne, dtype=bool)
        if drop_e >= 0:
            mask[drop_e] = False
        vm, va, pg, qg = np.split(x[k], [nb, 2 * nb, 2 * nb + ng])
        if (vm <= 0.0).any():
            return dict(ok=False, kkt=float("inf"), error="nonpositive_vm")

        f, t = grid.f_idx[mask], grid.t_idx[mask]
        i, j = np.r_[f, t], np.r_[t, f]
        b_adm = np.r_[grid.Gff[mask] - 1j * grid.Bff[mask], grid.Gtt[mask] - 1j * grid.Btt[mask]] * (vm[i] ** 2)
        c_adm = (
            np.r_[grid.Gft[mask] - 1j * grid.Bft[mask], grid.Gtf[mask] - 1j * grid.Btf[mask]]
            * vm[i] * vm[j] * np.exp(1j * (va[i] - va[j]))
        )
        S = b_adm + c_adm
        sh = (grid.gs_pu - 1j * grid.bs_pu) * (vm**2)

        gen_b = grid.gen_bus_idx
        P = sums(gen_b, pg) - demand[:nb] - sums(i, S.real) - sh.real
        Q = sums(gen_b, qg) - demand[nb:] - sums(i, S.imag) - sh.imag
        max_pf = max(max_pf, float(max(np.max(np.abs(P)), np.max(np.abs(Q)), abs(va[slack]))))

        lp, lq = lam_p[k], lam_q[k]
        rated_e = grid.has_rate_mask[mask]
        rated = np.tile(rated_e, 2)
        mu_flat = np.r_[mu_th[k][:, 0], mu_th[k][:, 1]]
        mu_rated = mu_flat[rated]
        rate = np.tile(grid.rate_a[mask] * (1.0 if k == 0 else emerg_mult), 2)[rated]

        w = -lp[i] + 1j * lq[i]
        w[rated] += 2.0 * mu_rated * S[rated].conj()
        dv = (sums(i, (w * (2.0 * b_adm + c_adm)).real) + sums(j, (w * c_adm).real) - 2.0 * (lp * sh.real + lq * sh.imag)) / vm
        da = sums(i, -(w * c_adm).imag) + sums(j, (w * c_adm).imag) + sums(f, gamma_ang[k]) - sums(t, gamma_ang[k])

        if k == 0:
            grad_pg = (2.0 * grid.c2 * pg + grid.c1) / grid.cost_scale + lp[gen_b]
            if nc > 0 and k_cont > 0:
                np.add.at(grad_pg, cpl_gens_i, -np.sum(pi_cpl, axis=0))
        else:
            grad_pg = lp[gen_b].copy()
            if nc > 0:
                np.add.at(grad_pg, cpl_gens_i, pi_cpl[k - 1])
        grad = np.r_[dv, da, grad_pg, lq[gen_b]]
        z = lam_x[k]
        max_stat = max(max_stat, float(np.max(np.abs((grad + z)[free]), initial=0.0)))

        gap = hi_base - x[k]
        low = x[k] - lo_base
        max_fb_box = max(
            max_fb_box,
            _fb(gap[free_hi], np.maximum(0.0, z[free_hi])),
            _fb(low[free_lo], np.maximum(0.0, -z[free_lo])),
            _err(z[free_unb_hi]),
            _err(-z[free_unb_lo]),
        )
        max_fb_th = max(max_fb_th, _fb(rate**2 - np.abs(S[rated]) ** 2, mu_rated))
        max_dual_neg = max(max_dual_neg, _err(-mu_rated))

        diff = va[f] - va[t]
        bk = bounds[mask]
        m_lo = diff - bk[:, 0]
        m_hi = bk[:, 1] - diff
        max_fb_ang = max(
            max_fb_ang,
            _fb(m_lo, np.maximum(-gamma_ang[k], 0.0)),
            _fb(m_hi, np.maximum(gamma_ang[k], 0.0)),
        )
        max_ineq = max(
            max_ineq,
            _err(-m_lo),
            _err(-m_hi),
            _err(-low),
            _err(-gap),
            _err(np.abs(S[rated]) - rate),
        )

        if k > 0 and nc > 0:
            delta_pg = pg[cpl_gens_i] - pg0[cpl_gens_i]
            pi_k = pi_cpl[k - 1]
            is_eq = cpl_deltas_f <= 1e-12
            if np.any(is_eq):
                max_cpl_viol = max(max_cpl_viol, float(np.max(np.abs(delta_pg[is_eq]))))
            is_box = ~is_eq
            if np.any(is_box):
                d_hi = cpl_deltas_f[is_box] - delta_pg[is_box]
                d_lo = delta_pg[is_box] + cpl_deltas_f[is_box]
                max_cpl_viol = max(max_cpl_viol, _err(-d_hi), _err(-d_lo))
                max_fb_cpl = max(
                    max_fb_cpl,
                    _fb(d_hi, np.maximum(pi_k[is_box], 0.0)),
                    _fb(d_lo, np.maximum(-pi_k[is_box], 0.0)),
                )

    cost = float(np.sum((grid.c2 * pg0 + grid.c1) * pg0 + grid.c0))
    kkt = max(max_pf, max_stat, max_fb_box, max_fb_th, max_fb_ang, max_cpl_viol, max_fb_cpl, max_dual_neg)
    return dict(
        ok=bool(np.isfinite(kkt) and np.isfinite(max_ineq) and max(kkt, max_ineq) < 1e-5),
        cost=cost,
        kkt=kkt,
        pf=max_pf,
        stationarity=max_stat,
        fb_box=max_fb_box,
        fb_line=max_fb_th,
        fb_angle=max_fb_ang,
        cpl_viol=max_cpl_viol,
        fb_cpl=max_fb_cpl,
        ineq=max_ineq,
    )


class ArrowheadScopfSolver:
    """Exact coupled Block-Arrowhead Schur preventive/corrective AC-SCOPF solver."""

    def __init__(
        self,
        grid: Grid,
        bounds: np.ndarray,
        demand: np.ndarray,
        outages: list[int],
        cpl_gens: np.ndarray,
        cpl_deltas: np.ndarray,
        *,
        emerg_mult: float = 1.0,
        n_threads: int = 8,
    ):
        self.lib = get_library()
        self.grid = grid
        self.bounds = np.ascontiguousarray(bounds, dtype=np.float64)
        self.demand = demand
        cut = np.asarray(outages)
        if cut.ndim != 1 or (cut.size and cut.dtype.kind not in "iu") or np.any(
            (cut < -1) | (cut >= grid.ne)
        ):
            raise ValueError("outages must be valid branch indices or -1")
        self.outages = [int(e) for e in cut]
        self.emerg_mult = float(emerg_mult)
        if not math.isfinite(self.emerg_mult) or self.emerg_mult <= 0.0:
            raise ValueError("emergency multiplier must be positive and finite")
        coupled = np.asarray(cpl_gens)
        if (coupled.ndim != 1 or (coupled.size and coupled.dtype.kind not in "iu")
                or np.any((coupled < 0) | (coupled >= grid.ng))
                or np.unique(coupled).size != coupled.size):
            raise ValueError("coupled generator indices must be valid and unique")
        if self.bounds.shape != (grid.ne, 2) or np.shape(demand) != (2 * grid.nb,):
            raise ValueError("invalid AC demand or angle bounds")
        self.cpl_gens = np.ascontiguousarray(cpl_gens, dtype=np.uintp)
        self.cpl_deltas = np.ascontiguousarray(cpl_deltas, dtype=np.float64)
        if (self.cpl_deltas.shape != self.cpl_gens.shape or np.any(self.cpl_deltas < 0.0)
                or not np.isfinite(self.cpl_deltas).all()):
            raise ValueError("each coupled generator needs a finite nonnegative ramp")
        self.k_cont = len(self.outages)
        self.nc = len(self.cpl_gens)

        ends, buses, lines, ang_bounds, gens, _, load = _pack_raw_tables(grid, bounds, demand)
        if (ends.shape != (grid.ne, 2) or lines.shape != (grid.ne, 9)
                or buses.shape != (grid.nb, 6) or gens.shape != (grid.ng, 7)):
            raise ValueError("invalid AC equipment dimensions")
        self._active_edges = (grid.ne, *(grid.ne - int(e >= 0) for e in self.outages))
        self._dimensions = (grid.nb, grid.ne, grid.ng, self.k_cont, self.nc)
        out_arr = np.ascontiguousarray(self.outages, dtype=np.int64)
        self.ptr = self.lib.ng_arrowhead_create(
            grid.nb,
            grid.ne,
            grid.ng,
            self.k_cont,
            ends,
            buses,
            lines,
            ang_bounds,
            gens,
            load,
            out_arr.ctypes.data if self.k_cont > 0 else 0,
            self.emerg_mult,
            self.nc,
            self.cpl_gens.ctypes.data if self.nc > 0 else 0,
            self.cpl_deltas.ctypes.data if self.nc > 0 else 0,
            int(n_threads),
        )
        if not self.ptr:
            raise RuntimeError("ng_arrowhead_create failed")
        weakref.finalize(self, self.lib.ng_arrowhead_destroy, self.ptr)

    def solve(self, max_iter: int = 150, tol: float = 1e-7) -> dict[str, Any]:
        nb, ne, ng = self.grid.nb, self.grid.ne, self.grid.ng
        if (nb, ne, ng, self.k_cont, self.nc) != self._dimensions:
            raise ValueError("SCOPF dimensions changed after construction")
        if max_iter < 0 or max_iter > 2**30 - 2 or not math.isfinite(tol) or tol <= 0:
            raise ValueError("invalid SCOPF iteration limit or tolerance")
        n_scen = self.k_cont + 1
        active_edges = self._active_edges
        tot_edges = sum(active_edges)

        bus_out = np.zeros((n_scen, nb, 6), dtype=np.float64)
        gen_out = np.zeros((n_scen, ng, 4), dtype=np.float64)
        th_out = np.zeros((tot_edges, 2), dtype=np.float64)
        ang_out = np.zeros(tot_edges, dtype=np.float64)
        ramp_out = np.zeros((max(self.k_cont, 1), max(self.nc, 1)), dtype=np.float64)
        timing = np.zeros(7, dtype=np.float64)

        iters = int(
            self.lib.ng_arrowhead_solve(
                self.ptr,
                int(max_iter),
                float(tol),
                bus_out,
                gen_out,
                th_out,
                ang_out,
                ramp_out.ctypes.data if (self.k_cont > 0 and self.nc > 0) else 0,
                timing,
            )
        )
        converged = iters >= 0
        x = np.zeros((n_scen, 2 * nb + 2 * ng), dtype=np.float64)
        lam_x = np.zeros((n_scen, 2 * nb + 2 * ng), dtype=np.float64)
        lam_p = np.zeros((n_scen, nb), dtype=np.float64)
        lam_q = np.zeros((n_scen, nb), dtype=np.float64)
        mu_th, gamma_ang = [], []
        e_off = 0
        for k in range(n_scen):
            x[k, :nb] = bus_out[k, :, 0]
            x[k, nb : 2 * nb] = bus_out[k, :, 1]
            x[k, 2 * nb : 2 * nb + ng] = gen_out[k, :, 0]
            x[k, 2 * nb + ng :] = gen_out[k, :, 1]
            lam_p[k] = bus_out[k, :, 2]
            lam_q[k] = bus_out[k, :, 3]
            lam_x[k, :nb] = bus_out[k, :, 4]
            lam_x[k, nb : 2 * nb] = bus_out[k, :, 5]
            lam_x[k, 2 * nb : 2 * nb + ng] = gen_out[k, :, 2]
            lam_x[k, 2 * nb + ng :] = gen_out[k, :, 3]
            ek = active_edges[k]
            mu_th.append(th_out[e_off : e_off + ek].copy())
            gamma_ang.append(ang_out[e_off : e_off + ek].copy())
            e_off += ek

        pi_cpl = (
            ramp_out[: self.k_cont, : self.nc].copy()
            if (self.k_cont > 0 and self.nc > 0)
            else np.zeros((self.k_cont, self.nc), dtype=np.float64)
        )
        sol = dict(x=x, lam_p=lam_p, lam_q=lam_q, lam_x=lam_x, mu_th=mu_th, gamma_ang=gamma_ang, pi_cpl=pi_cpl)
        audit = verify_scopf_kkt(
            self.grid, self.bounds, self.demand, self.outages, self.cpl_gens, self.cpl_deltas, sol, emerg_mult=self.emerg_mult
        )
        return dict(
            ok=bool(converged and audit["ok"]),
            converged=converged,
            iters=iters if converged else -iters - 1,
            wall_ms=float(timing[0]),
            sol=sol,
            audit=audit,
        )


# ============================================================================
# 4. Multi-Period Time-Coupled `MP-BlockTridiag` AC-OPF + BESS + Ramps
# ============================================================================


def build_mp_scenario(
    grid: Grid,
    bounds: np.ndarray,
    base_demand: np.ndarray,
    *,
    T: int = 24,
    n_bess: int | None = None,
    ramp_rate_per_hr: float = 0.15,
) -> dict[str, Any]:
    """Build a realistic T-period diurnal load + solar duck-curve + wind + BESS + ramp scenario."""
    nb, ng = grid.nb, grid.ng
    dt = 24.0 / float(T)
    pd0 = base_demand[:nb].copy()
    qd0 = base_demand[nb:].copy()

    hours = (np.arange(T) + 0.5) * dt
    load_mult = (
        0.92
        - 0.08 * np.cos(2.0 * np.pi * (hours - 3.5) / 24.0)
        + 0.045 * np.exp(-0.5 * ((hours - 19.0) / 2.2) ** 2)
        + 0.025 * np.exp(-0.5 * ((hours - 10.0) / 2.5) ** 2)
    )
    solar_raw = np.maximum(0.0, np.sin(np.pi * (hours - 6.0) / 12.0)) ** 1.6
    solar_raw[(hours <= 6.0) | (hours >= 18.0)] = 0.0
    wind_raw = 0.60 + 0.35 * np.cos(2.0 * np.pi * (hours - 2.0) / 24.0) + 0.05 * np.sin(4.0 * np.pi * hours / 24.0)

    pos_load = np.flatnonzero(pd0 > 1e-4)
    total_pd0 = float(pd0[pos_load].sum())
    w_bus = pd0[pos_load] / max(total_pd0, 1e-9)
    share = np.zeros(nb, dtype=np.float64)
    share[pos_load] = w_bus

    pd_t = np.empty((T, nb), dtype=np.float64)
    qd_t = np.empty((T, nb), dtype=np.float64)
    for t in range(T):
        pd_t[t] = load_mult[t] * pd0 - (0.09 * total_pd0 * solar_raw[t] + 0.04 * total_pd0 * wind_raw[t]) * share
        qd_t[t] = load_mult[t] * qd0

    span = grid.pg_max - grid.pg_min
    ramp_limits = np.full(ng, np.inf, dtype=np.float64)
    free = grid.free_pg_mask
    ramp_limits[free] = np.maximum(ramp_rate_per_hr * dt * span[free], 0.02 * dt)

    if n_bess is None:
        n_bess = 2 if nb <= 30 else (6 if nb <= 150 else (10 if nb <= 500 else 20))
    n_bess = min(n_bess, len(pos_load))
    top_buses = pos_load[np.argsort(-pd0[pos_load])[:n_bess]]
    fleet_p = 0.06 * total_pd0
    bess_w = pd0[top_buses] / pd0[top_buses].sum()
    bess = np.zeros((n_bess, 11), dtype=np.float64)
    cs = float(grid.cost_scale)
    for s, bi in enumerate(top_buses):
        pmax = max(float(fleet_p * bess_w[s]), 0.05)
        ecap = 4.0 * pmax
        bess[s] = [
            float(bi), pmax, pmax, 0.10 * ecap, 0.90 * ecap, 0.50 * ecap, 0.50 * ecap,
            0.95, 0.95, 1e-4 * cs, 1e-5 * cs,
        ]
    return dict(
        grid=grid, bounds=bounds, base_demand=base_demand, T=T, dt=dt,
        pd_t=pd_t, qd_t=qd_t, ramp_limits=ramp_limits, bess=bess,
    )


def verify_mp_kkt(sc: dict[str, Any], sol: dict[str, Any], tol: float = 1e-5) -> dict[str, Any]:
    """Independent float64 multi-period AC-OPF + BESS + ramps + elastic PQ/thermal + HVDC + energy-window KKT auditor."""
    g: Grid = sc["grid"]
    bounds = sc["bounds"]
    T = int(sc["T"])
    dt_scalar = float(sc["dt"])
    dt_t = np.asarray(sc["dt_t"], dtype=np.float64) if sc.get("dt_t") is not None else np.full(T, dt_scalar, dtype=np.float64)
    nb, ne, ng = g.nb, g.ne, g.ng
    bess = np.asarray(sc["bess"], dtype=np.float64) if sc.get("bess") is not None else np.zeros((0, 11), dtype=np.float64)
    ns = len(bess)
    cs = float(g.cost_scale)

    gen_pb = np.asarray(sc["gen_period_bounds"], dtype=np.float64) if sc.get("gen_period_bounds") is not None else None
    ramp_dn_up = np.asarray(sc["ramp_dn_up"], dtype=np.float64) if sc.get("ramp_dn_up") is not None else None
    bus_shunts_t = np.asarray(sc["bus_period_shunts"], dtype=np.float64) if sc.get("bus_period_shunts") is not None else None
    lines_t = np.asarray(sc["lines_period"], dtype=np.float64) if sc.get("lines_period") is not None else None
    bus_pq_cfg_opt = sc.get("bus_pq_tcrp")
    th_cfg_opt = sc.get("thermal_tcrp")
    hvdc: HvdcConfig | None = sc.get("hvdc")
    ewins: EnergyWindowConfig | None = sc.get("energy_windows")

    # Determine active ramp generators (mirrors MpGrid::rebuild_ramp_list)
    if ramp_dn_up is not None and T > 1:
        has_fin_ramp = np.any(np.isfinite(ramp_dn_up), axis=(0, 2))
        if gen_pb is not None:
            has_free_p = np.any(gen_pb[:, :, 1] > gen_pb[:, :, 0], axis=0)
        else:
            has_free_p = g.free_pg_mask
        ramp_gens = np.flatnonzero(has_fin_ramp & has_free_p)
    else:
        ramp_limits = np.asarray(sc["ramp_limits"], dtype=np.float64)
        if gen_pb is not None:
            has_free_p = np.any(gen_pb[:, :, 1] > gen_pb[:, :, 0], axis=0)
        else:
            has_free_p = g.free_pg_mask
        ramp_gens = np.flatnonzero(np.isfinite(ramp_limits) & (ramp_limits > 0.0) & has_free_p)

    # Normalize optional elastic bus P/Q config to (T, nb, 6) scaled
    pq_cfg_arr: np.ndarray | None = None
    if bus_pq_cfg_opt is not None:
        if isinstance(bus_pq_cfg_opt, BusPqTcrpConfig):
            if bus_pq_cfg_opt.enabled:
                pq_cfg_arr = bus_pq_cfg_opt.to_mp_solver_array(g, dt_t)
        elif isinstance(bus_pq_cfg_opt, np.ndarray):
            pq_cfg_arr = np.asarray(bus_pq_cfg_opt, dtype=np.float64)
        else:
            pq_cfg_arr = np.stack([c.to_solver_array(g) for c in bus_pq_cfg_opt], axis=0)

    # Normalize optional thermal TCRP config to (T, ne, 3) scaled
    th_cfg_arr: np.ndarray | None = None
    if th_cfg_opt is not None:
        if isinstance(th_cfg_opt, ThermalTcrpConfig):
            if th_cfg_opt.enabled:
                base_th = th_cfg_opt.to_solver_array(g)
                th_cfg_arr = np.empty((T, ne, 3), dtype=np.float64)
                for t in range(T):
                    th_cfg_arr[t, :, 0] = base_th[:, 0]
                    th_cfg_arr[t, :, 1] = np.where(np.isfinite(base_th[:, 1]), base_th[:, 1] * dt_t[t], np.inf)
                    th_cfg_arr[t, :, 2] = np.where(np.isfinite(base_th[:, 2]), base_th[:, 2] * dt_t[t], np.inf)
        elif isinstance(th_cfg_opt, np.ndarray):
            th_cfg_arr = np.asarray(th_cfg_opt, dtype=np.float64)
        else:
            th_cfg_arr = np.stack([c.to_solver_array(g) for c in th_cfg_opt], axis=0)

    vm, va, pg, qg = sol["vm"], sol["va"], sol["pg"], sol["qg"]
    pc, pd_s, soc = sol["pc"], sol["pd"], sol["soc"]
    lp, lq = sol["lp"], sol["lq"]
    mu_th, mu_ang = sol["mu_th"], sol["mu_ang"]
    mu_v, mu_a, mu_pg, mu_qg = sol["mu_v"], sol["mu_a"], sol["mu_pg"], sol["mu_qg"]
    gamma = sol["gamma"]
    mu_pc, mu_pd, mu_e = sol["mu_pc"], sol["mu_pd"], sol["mu_e"]
    nu_ramp = sol["nu_ramp"]
    pq_sl = sol.get("bus_pq_slacks")
    th_sl = sol.get("thermal_slacks")
    hvdc_sol = sol.get("hvdc_sol")
    ewin_st = sol.get("energy_windows")

    bess_bus = bess[:, 0].astype(np.int64) if ns > 0 else np.empty(0, dtype=np.int64)
    f, t_idx = g.f_idx, g.t_idx
    i_end, j_end = np.r_[f, t_idx], np.r_[t_idx, f]
    n_dc = hvdc.n_dc if (hvdc is not None and hvdc.n_dc > 0) else 0
    dc_ends_o, dc_params_s = hvdc.to_solver_arrays(None, cs) if (n_dc > 0 and hvdc is not None) else (None, None)

    n_win = ewins.n_win if (ewins is not None and ewins.n_win > 0) else 0
    win_meta, win_spec = ewins.to_solver_arrays(cs) if (n_win > 0 and ewins is not None) else (None, None)

    max_pf = max_soc = max_ramp_viol = max_ineq = max_stat = max_fb = 0.0
    max_ewin_viol = 0.0
    total_cost = 0.0
    bus_p_penalty = 0.0
    bus_q_penalty = 0.0
    thermal_penalty = 0.0
    ewin_penalty = 0.0

    for t in range(T):
        dt = float(dt_t[t])
        v_t, a_t, pg_t, qg_t = vm[t], va[t], pg[t], qg[t]
        if lines_t is not None:
            lt = lines_t[t]
            Gff, Bff, Gft, Bft, Gtt, Btt, Gtf, Btf, rsq = lt.T
            has_rate = np.isfinite(rsq) & (rsq > 0.0)
            rate_e = np.where(has_rate, np.sqrt(np.maximum(rsq, 0.0)), np.inf)
        else:
            Gff, Bff, Gft, Bft, Gtt, Btt, Gtf, Btf = g.Gff, g.Bff, g.Gft, g.Bft, g.Gtt, g.Btt, g.Gtf, g.Btf
            has_rate = g.has_rate_mask
            rate_e = g.rate_a

        rated_2 = np.tile(has_rate, 2)
        rate_2 = np.tile(rate_e, 2)[rated_2]

        b_adm = np.r_[Gff - 1j * Bff, Gtt - 1j * Btt] * (v_t[i_end] ** 2)
        c_adm = (
            np.r_[Gft - 1j * Bft, Gtf - 1j * Btf]
            * v_t[i_end] * v_t[j_end] * np.exp(1j * (a_t[i_end] - a_t[j_end]))
        )
        S = b_adm + c_adm
        gs_t = bus_shunts_t[t, :, 0] if bus_shunts_t is not None else g.gs_pu
        bs_t = bus_shunts_t[t, :, 1] if bus_shunts_t is not None else g.bs_pu
        sh = (gs_t - 1j * bs_t) * (v_t**2)

        P = np.bincount(g.gen_bus_idx, pg_t, minlength=nb) - sc["pd_t"][t] - np.bincount(i_end, S.real, minlength=nb) - sh.real
        Q = np.bincount(g.gen_bus_idx, qg_t, minlength=nb) - sc["qd_t"][t] - np.bincount(i_end, S.imag, minlength=nb) - sh.imag
        if ns > 0:
            P += np.bincount(bess_bus, pd_s[t] - pc[t], minlength=nb)

        # Native HVDC contribution & KKT
        if n_dc > 0 and hvdc_sol is not None and dc_ends_o is not None and dc_params_s is not None:
            for d in range(n_dc):
                fb, tb = int(dc_ends_o[d, 0]), int(dc_ends_o[d, 1])
                p_dc, q_fr, q_to, m_p, m_qf, m_qt = hvdc_sol[t, d]
                pmin_d, pmax_d, qfmin, qfmax, qtmin, qtmax, l0, l1, sfr_m, sto_m, c1_s, c2_s = dc_params_s[d]
                has_loss = (l0 > 0.0) or (l1 > 0.0)
                if not has_loss:
                    p_fr, p_to = p_dc, -p_dc
                    grad_p = dt * (c1_s + 2.0 * c2_s * p_dc) - lp[t, fb] + lp[t, tb]
                    if pmax_d - pmin_d > 1e-9 and (not (np.isfinite(sfr_m) and sfr_m > 0.0)) and (not (np.isfinite(sto_m) and sto_m > 0.0)):
                        max_stat = max(max_stat, abs(grad_p + m_p))
                else:
                    if p_dc >= 0.0:
                        p_fr = p_dc
                        p_to = -p_dc + l0 + l1 * p_dc
                    else:
                        p_fr = p_dc + l0 - l1 * p_dc
                        p_to = -p_dc
                P[fb] -= p_fr
                P[tb] -= p_to
                Q[fb] -= q_fr
                Q[tb] -= q_to
                max_ineq = max(
                    max_ineq,
                    max(0.0, p_dc - pmax_d), max(0.0, pmin_d - p_dc),
                    max(0.0, q_fr - qfmax), max(0.0, qfmin - q_fr),
                    max(0.0, q_to - qtmax), max(0.0, qtmin - q_to),
                )
                if not has_loss:
                    if np.isfinite(sfr_m) and sfr_m > 0.0:
                        max_ineq = max(max_ineq, math.hypot(p_fr, q_fr) - sfr_m)
                    if np.isfinite(sto_m) and sto_m > 0.0:
                        max_ineq = max(max_ineq, math.hypot(p_to, q_to) - sto_m)
                    total_cost += dt * cs * (c2_s * p_dc * p_dc + c1_s * p_dc)

        # Elastic bus P/Q mismatch slacks
        if pq_cfg_arr is not None and pq_sl is not None:
            sp_p1, sp_p2, sp_n1, sp_n2 = pq_sl[t, :, 0], pq_sl[t, :, 1], pq_sl[t, :, 2], pq_sl[t, :, 3]
            sq_p1, sq_p2, sq_n1, sq_n2 = pq_sl[t, :, 8], pq_sl[t, :, 9], pq_sl[t, :, 10], pq_sl[t, :, 11]
            P = P + (sp_p1 + sp_p2) - (sp_n1 + sp_n2)
            Q = Q + (sq_p1 + sq_p2) - (sq_n1 + sq_n2)
            for i in range(nb):
                wp1, cp1, cp2, wq1, cq1, cq2 = pq_cfg_arr[t, i]
                if np.isfinite(cp1):
                    bus_p_penalty += cs * (cp1 * (sp_p1[i] + sp_n1[i]) + cp2 * (sp_p2[i] + sp_n2[i]))
                    mp1, mp2, mn1, mn2 = pq_sl[t, i, 4], pq_sl[t, i, 5], pq_sl[t, i, 6], pq_sl[t, i, 7]
                    max_stat = max(max_stat, abs(cp2 + lp[t, i] - mp2), abs(cp2 - lp[t, i] - mn2))
                    max_fb = max(max_fb, _fb(np.array([sp_p2[i]]), np.array([mp2])), _fb(np.array([sp_n2[i]]), np.array([mn2])))
                    if wp1 > 0.0:
                        max_stat = max(max_stat, abs(cp1 + lp[t, i] + mp1), abs(cp1 - lp[t, i] + mn1))
                if np.isfinite(cq1):
                    bus_q_penalty += cs * (cq1 * (sq_p1[i] + sq_n1[i]) + cq2 * (sq_p2[i] + sq_n2[i]))
                    mq1, mq2, mqn1, mqn2 = pq_sl[t, i, 12], pq_sl[t, i, 13], pq_sl[t, i, 14], pq_sl[t, i, 15]
                    max_stat = max(max_stat, abs(cq2 + lq[t, i] - mq2), abs(cq2 - lq[t, i] - mqn2))
                    max_fb = max(max_fb, _fb(np.array([sq_p2[i]]), np.array([mq2])), _fb(np.array([sq_n2[i]]), np.array([mqn2])))
                    if wq1 > 0.0:
                        max_stat = max(max_stat, abs(cq1 + lq[t, i] + mq1), abs(cq1 - lq[t, i] + mqn1))

        slack_err = float(np.max(np.abs(a_t[g.slack_idx]), initial=0.0))
        max_pf = max(max_pf, float(max(np.max(np.abs(P)), np.max(np.abs(Q)), slack_err)))

        mu_flat = np.r_[mu_th[t, :, 0], mu_th[t, :, 1]][rated_2]
        w = -lp[t, i_end] + 1j * lq[t, i_end]
        w[rated_2] += 2.0 * mu_flat * S[rated_2].conj()
        dv = (
            np.bincount(i_end, (w * (2.0 * b_adm + c_adm)).real, minlength=nb)
            + np.bincount(j_end, (w * c_adm).real, minlength=nb)
            - 2.0 * (lp[t] * sh.real + lq[t] * sh.imag)
        ) / v_t
        da = (
            np.bincount(i_end, -(w * c_adm).imag, minlength=nb)
            + np.bincount(j_end, (w * c_adm).imag, minlength=nb)
            + np.bincount(f, mu_ang[t], minlength=nb)
            - np.bincount(t_idx, mu_ang[t], minlength=nb)
        )
        if gen_pb is not None:
            pmin_t, pmax_t, qmin_t, qmax_t, c2_t, c1_t = gen_pb[t].T
            c0_t = np.zeros(ng, dtype=np.float64)
            free_p_t = (pmax_t - pmin_t) > 1e-9
            free_q_t = (qmax_t - qmin_t) > 1e-9
        else:
            pmin_t, pmax_t, qmin_t, qmax_t = g.pg_min, g.pg_max, g.qg_min, g.qg_max
            c2_t, c1_t, c0_t = g.c2, g.c1, g.c0
            free_p_t, free_q_t = g.free_pg_mask, g.free_qg_mask

        grad_pg = dt * (2.0 * c2_t * pg_t + c1_t) / cs + lp[t, g.gen_bus_idx]
        if len(ramp_gens) > 0 and nu_ramp.shape[1] == len(ramp_gens):
            if t < T - 1:
                grad_pg[ramp_gens] -= nu_ramp[t]
            if t > 0:
                grad_pg[ramp_gens] += nu_ramp[t - 1]
        if n_win > 0 and ewin_st is not None and win_meta is not None:
            for w_i in range(n_win):
                gi_w, t0_w, t1_w = int(win_meta[w_i, 0]), int(win_meta[w_i, 1]), int(win_meta[w_i, 2])
                if t0_w <= t <= t1_w:
                    grad_pg[gi_w] += dt * float(ewin_st[w_i, 3])
        grad_qg = lq[t, g.gen_bus_idx]

        free_v = (g.vm_max - g.vm_min) > 1e-9
        max_stat = max(
            max_stat,
            float(np.max(np.abs((dv + mu_v[t])[free_v]), initial=0.0)),
            float(np.max(np.abs((da + mu_a[t])[g.non_slack_mask]), initial=0.0)),
            float(np.max(np.abs((grad_pg + mu_pg[t])[free_p_t]), initial=0.0)),
            float(np.max(np.abs((grad_qg + mu_qg[t])[free_q_t]), initial=0.0)),
        )

        # Thermal limits (hard or elastic 2-tier)
        if th_cfg_arr is not None and th_sl is not None:
            r_eff_e = rate_e.copy()
            for e in range(ne):
                if has_rate[e] and np.isfinite(th_cfg_arr[t, e, 1]):
                    w1, c1_s, c2_s = th_cfg_arr[t, e]
                    s1, s2, m1, m2 = th_sl[t, e]
                    r_eff_e[e] = rate_e[e] + s1 + s2
                    thermal_penalty += cs * (c1_s * s1 + c2_s * s2)
                    max_ineq = max(max_ineq, -s1, s1 - w1 if w1 > 0.0 else 0.0, -s2)
            r_eff_2 = np.tile(r_eff_e, 2)[rated_2]
        else:
            r_eff_2 = rate_2

        diff = a_t[f] - a_t[t_idx]
        max_ineq = max(
            max_ineq,
            _err(np.abs(S[rated_2]) - r_eff_2),
            _err(v_t - g.vm_max),
            _err(g.vm_min - v_t),
            _err(pg_t - pmax_t),
            _err(pmin_t - pg_t),
            _err(qg_t - qmax_t),
            _err(qmin_t - qg_t),
            _err(diff - bounds[:, 1]),
            _err(bounds[:, 0] - diff),
        )
        max_fb = max(
            max_fb,
            _fb(r_eff_2**2 - np.abs(S[rated_2]) ** 2, mu_flat),
            _fb(diff - bounds[:, 0], np.maximum(-mu_ang[t], 0.0)),
            _fb(bounds[:, 1] - diff, np.maximum(mu_ang[t], 0.0)),
        )
        total_cost += dt * float(np.sum((c2_t * pg_t + c1_t) * pg_t + c0_t))

        if ns > 0:
            e_prev = bess[:, 5] if t == 0 else soc[t - 1]
            e_exp = e_prev + dt * (bess[:, 7] * pc[t] - pd_s[t] / bess[:, 8])
            max_soc = max(max_soc, float(np.max(np.abs(soc[t] - e_exp))))
            e_lo = bess[:, 6] if t == T - 1 else bess[:, 3]
            max_ineq = max(
                max_ineq,
                _err(-pc[t]), _err(pc[t] - bess[:, 1]),
                _err(-pd_s[t]), _err(pd_s[t] - bess[:, 2]),
                _err(e_lo - soc[t]), _err(soc[t] - bess[:, 4]),
            )
            gam_next = gamma[t + 1] if t < T - 1 else 0.0
            g_pc = dt * (2.0 * bess[:, 9] * pc[t] + bess[:, 10]) / cs - lp[t, bess_bus] - dt * bess[:, 7] * gamma[t] + mu_pc[t]
            g_pd = dt * (2.0 * bess[:, 9] * pd_s[t] + bess[:, 10]) / cs + lp[t, bess_bus] + (dt / bess[:, 8]) * gamma[t] + mu_pd[t]
            g_e = gamma[t] - gam_next + mu_e[t]
            max_stat = max(
                max_stat,
                float(np.max(np.abs(g_pc))),
                float(np.max(np.abs(g_pd))),
                float(np.max(np.abs(g_e))),
            )
            max_fb = max(
                max_fb,
                _fb(bess[:, 1] - pc[t], np.maximum(0.0, mu_pc[t])),
                _fb(pc[t], np.maximum(0.0, -mu_pc[t])),
                _fb(bess[:, 2] - pd_s[t], np.maximum(0.0, mu_pd[t])),
                _fb(pd_s[t], np.maximum(0.0, -mu_pd[t])),
                _fb(bess[:, 4] - soc[t], np.maximum(0.0, mu_e[t])),
                _fb(soc[t] - e_lo, np.maximum(0.0, -mu_e[t])),
            )
            total_cost += dt * float(np.sum(bess[:, 9] * (pc[t] ** 2 + pd_s[t] ** 2) + bess[:, 10] * (pc[t] + pd_s[t])))

    if len(ramp_gens) > 0 and T > 1:
        for t in range(T - 1):
            dp = pg[t + 1, ramp_gens] - pg[t, ramp_gens]
            if ramp_dn_up is not None:
                rd_lim = ramp_dn_up[t, ramp_gens, 0]
                ru_lim = ramp_dn_up[t, ramp_gens, 1]
            else:
                rlim = np.asarray(sc["ramp_limits"], dtype=np.float64)[ramp_gens]
                rd_lim = rlim
                ru_lim = rlim
            fin_ru = np.isfinite(ru_lim)
            fin_rd = np.isfinite(rd_lim)
            if np.any(fin_ru):
                max_ramp_viol = max(max_ramp_viol, _err(dp[fin_ru] - ru_lim[fin_ru]))
                if nu_ramp.shape[1] == len(ramp_gens):
                    max_fb = max(max_fb, _fb(ru_lim[fin_ru] - dp[fin_ru], np.maximum(nu_ramp[t, fin_ru], 0.0)))
            if np.any(fin_rd):
                max_ramp_viol = max(max_ramp_viol, _err(-dp[fin_rd] - rd_lim[fin_rd]))
                if nu_ramp.shape[1] == len(ramp_gens):
                    max_fb = max(max_fb, _fb(rd_lim[fin_rd] + dp[fin_rd], np.maximum(-nu_ramp[t, fin_rd], 0.0)))

    if n_win > 0 and ewin_st is not None and win_meta is not None and win_spec is not None:
        for w_i in range(n_win):
            gi_w, t0_w, t1_w = int(win_meta[w_i, 0]), int(win_meta[w_i, 1]), int(win_meta[w_i, 2])
            e_min_w, e_max_w, c_lb_s, c_ub_s = win_spec[w_i]
            e_calc = float(np.sum(dt_t[t0_w : t1_w + 1] * pg[t0_w : t1_w + 1, gi_w]))
            e_act, sl_lb, sl_ub, _ = ewin_st[w_i]
            max_ewin_viol = max(max_ewin_viol, abs(e_calc - e_act))
            if np.isfinite(e_min_w):
                if np.isfinite(c_lb_s):
                    ewin_penalty += cs * c_lb_s * max(0.0, e_min_w - e_calc)
                    max_ewin_viol = max(max_ewin_viol, max(0.0, e_min_w - e_calc - sl_lb))
                else:
                    max_ewin_viol = max(max_ewin_viol, max(0.0, e_min_w - e_calc))
            if np.isfinite(e_max_w):
                if np.isfinite(c_ub_s):
                    ewin_penalty += cs * c_ub_s * max(0.0, e_calc - e_max_w)
                    max_ewin_viol = max(max_ewin_viol, max(0.0, e_calc - e_max_w - sl_ub))
                else:
                    max_ewin_viol = max(max_ewin_viol, max(0.0, e_calc - e_max_w))

    kkt = max(max_pf, max_soc, max_ramp_viol, max_ewin_viol, max_ineq, max_stat, max_fb)
    return dict(
        ok=bool(np.isfinite(kkt) and kkt < tol),
        cost=total_cost,
        total_cost=total_cost + bus_p_penalty + bus_q_penalty + thermal_penalty + ewin_penalty,
        bus_p_penalty=bus_p_penalty,
        bus_q_penalty=bus_q_penalty,
        thermal_penalty=thermal_penalty,
        energy_window_penalty=ewin_penalty,
        kkt=kkt,
        pf=max_pf,
        soc_err=max_soc,
        ramp_viol=max_ramp_viol,
        ewin_viol=max_ewin_viol,
        ineq=max_ineq,
        stationarity=max_stat,
        fb=max_fb,
    )


class MpBlockTridiagSolver:
    """Pure-Rust zero-cancellation SPD `MP-BlockTridiag` multi-period AC-OPF + BESS +
    time-varying bounds/shunts/ramps + elastic P/Q/thermal + HVDC + energy-window solver."""

    def __init__(self, scenario: dict[str, Any]):
        self.sc = scenario
        self.lib = get_library()
        g: Grid = scenario["grid"]
        self.g = g
        self.T = int(scenario["T"])
        self.dt = float(scenario["dt"])
        self.dt_t = (
            np.ascontiguousarray(scenario["dt_t"], dtype=np.float64)
            if scenario.get("dt_t") is not None
            else np.full(self.T, self.dt, dtype=np.float64)
        )
        nb, ne, ng = g.nb, g.ne, g.ng
        self.nb, self.ne, self.ng = nb, ne, ng
        bess = (
            np.asarray(scenario["bess"], dtype=np.float64)
            if scenario.get("bess") is not None
            else np.zeros((0, 11), dtype=np.float64)
        )
        self.ns = len(bess)
        self.has_bus_pq_soft = False
        self.has_thermal_soft = False
        self.hvdc: HvdcConfig | None = None
        self.energy_windows: EnergyWindowConfig | None = None

        hvdc_opt: HvdcConfig | None = scenario.get("hvdc")
        ac_edges = np.column_stack((g.f_idx, g.t_idx))
        if hvdc_opt is not None and hvdc_opt.n_dc > 0:
            dc_e = np.column_stack((hvdc_opt.f_idx, hvdc_opt.t_idx))
            ord_edges = np.ascontiguousarray(np.vstack((ac_edges, dc_e)), dtype=np.uintp)
        else:
            ord_edges = np.ascontiguousarray(ac_edges, dtype=np.uintp)
        rank = np.empty(nb, dtype=np.uintp)
        self.lib.ng_mp_order(nb, int(len(ord_edges)), ord_edges, rank)
        self.rank = rank
        self.order = np.argsort(rank)

        ends_r = np.ascontiguousarray(np.column_stack((rank[g.f_idx], rank[g.t_idx])), dtype=np.uintp)
        amin = np.where(g.non_slack_mask, -np.inf, 0.0)
        amax = np.where(g.non_slack_mask, np.inf, 0.0)
        buses_r = np.ascontiguousarray(
            np.column_stack((g.gs_pu, g.bs_pu, g.vm_min, g.vm_max, amin, amax))[self.order],
            dtype=np.float64,
        )
        lines = np.ascontiguousarray(
            np.column_stack(
                (g.Gff, g.Bff, g.Gft, g.Bft, g.Gtt, g.Btt, g.Gtf, g.Btf, np.where(g.has_rate_mask, g.rate_a_sq, np.inf))
            ),
            dtype=np.float64,
        )
        ramp_limits = (
            np.asarray(scenario["ramp_limits"], dtype=np.float64)
            if scenario.get("ramp_limits") is not None
            else np.full(ng, np.inf, dtype=np.float64)
        )
        gens = np.ascontiguousarray(
            np.column_stack(
                (
                    rank[g.gen_bus_idx], g.pg_min, g.pg_max, g.qg_min, g.qg_max,
                    g.c2 / g.cost_scale, g.c1 / g.cost_scale, ramp_limits,
                )
            ),
            dtype=np.float64,
        )
        bess_r = np.zeros((self.ns, 11), dtype=np.float64)
        if self.ns > 0:
            bess_r[:, :] = bess
            bess_r[:, 0] = rank[bess[:, 0].astype(np.int64)]
            bess_r[:, 9] /= g.cost_scale
            bess_r[:, 10] /= g.cost_scale
            bess_r = np.ascontiguousarray(bess_r, dtype=np.float64)

        self.ptr = self.lib.ng_mp_create(
            self.T, self.dt, nb, ne, ng, self.ns,
            ends_r, buses_r, lines, gens,
            bess_r.ctypes.data if self.ns > 0 else 0,
        )
        if not self.ptr:
            raise RuntimeError("ng_mp_create failed")
        weakref.finalize(self, self.lib.ng_mp_destroy, self.ptr)

        # Apply optional extended scenario configurations
        if scenario.get("dt_t") is not None:
            self.set_dt_periods(scenario["dt_t"])
        if scenario.get("gen_period_bounds") is not None:
            self.set_gen_period_bounds(scenario["gen_period_bounds"])
        if scenario.get("ramp_dn_up") is not None:
            self.set_ramp_asymmetric(scenario["ramp_dn_up"])
        if scenario.get("bus_period_shunts") is not None:
            self.set_bus_period_shunts(scenario["bus_period_shunts"])
        if scenario.get("lines_period") is not None:
            self.set_lines_period(scenario["lines_period"])
        if scenario.get("bus_pq_tcrp") is not None:
            self.set_bus_pq_tcrp(scenario["bus_pq_tcrp"])
        if scenario.get("thermal_tcrp") is not None:
            self.set_thermal_tcrp(scenario["thermal_tcrp"])
        if hvdc_opt is not None:
            self.set_hvdc(hvdc_opt)
        if scenario.get("energy_windows") is not None:
            self.set_energy_windows(scenario["energy_windows"])

    @property
    def n_ramp(self) -> int:
        return int(self.lib.ng_mp_num_ramps(self.ptr))

    def set_dt_periods(self, dt_t: np.ndarray | None) -> None:
        if dt_t is None:
            rc = int(self.lib.ng_mp_set_dt_periods(self.ptr, 0))
            if rc != 0:
                raise ValueError(f"ng_mp_set_dt_periods(NULL) failed: rc={rc}")
            self.dt_t = np.full(self.T, self.dt, dtype=np.float64)
            self.sc["dt_t"] = None
            return
        arr = np.ascontiguousarray(dt_t, dtype=np.float64)
        if arr.shape != (self.T,):
            raise ValueError(f"dt_t must have shape ({self.T},), got {arr.shape}")
        rc = int(self.lib.ng_mp_set_dt_periods(self.ptr, arr.ctypes.data))
        if rc != 0:
            raise ValueError(f"ng_mp_set_dt_periods failed: rc={rc}")
        self.dt_t = arr
        self.sc["dt_t"] = arr

    def set_gen_period_bounds(self, bounds: np.ndarray | None, *, already_scaled: bool = False) -> None:
        """Set `[T, ng, 6]` = `[pmin, pmax, qmin, qmax, c2, c1]` (raw `$` unless `already_scaled=True`)."""
        if bounds is None:
            rc = int(self.lib.ng_mp_set_gen_period_bounds(self.ptr, 0))
            if rc != 0:
                raise ValueError(f"ng_mp_set_gen_period_bounds(NULL) failed: rc={rc}")
            self.sc["gen_period_bounds"] = None
            return
        arr = np.asarray(bounds, dtype=np.float64)
        if arr.shape != (self.T, self.ng, 6):
            raise ValueError(f"gen_period_bounds must have shape ({self.T}, {self.ng}, 6), got {arr.shape}")
        scaled = arr.copy()
        if not already_scaled:
            scaled[:, :, 4] /= self.g.cost_scale
            scaled[:, :, 5] /= self.g.cost_scale
        flat = np.ascontiguousarray(scaled.reshape(self.T * self.ng, 6), dtype=np.float64)
        rc = int(self.lib.ng_mp_set_gen_period_bounds(self.ptr, flat.ctypes.data))
        if rc != 0:
            raise ValueError(f"ng_mp_set_gen_period_bounds failed: rc={rc}")
        if already_scaled:
            raw = arr.copy()
            raw[:, :, 4] *= self.g.cost_scale
            raw[:, :, 5] *= self.g.cost_scale
            self.sc["gen_period_bounds"] = raw
        else:
            self.sc["gen_period_bounds"] = arr.copy()

    def set_ramp_asymmetric(self, ramp_dn_up: np.ndarray | None) -> None:
        """Set `[T - 1, ng, 2]` = `[rd_max, ru_max]` (`+inf` disables)."""
        if ramp_dn_up is None or self.T <= 1:
            rc = int(self.lib.ng_mp_set_ramp_asymmetric(self.ptr, 0))
            if rc != 0:
                raise ValueError(f"ng_mp_set_ramp_asymmetric(NULL) failed: rc={rc}")
            self.sc["ramp_dn_up"] = None
            return
        arr = np.ascontiguousarray(ramp_dn_up, dtype=np.float64)
        if arr.shape != (self.T - 1, self.ng, 2):
            raise ValueError(f"ramp_dn_up must have shape ({self.T - 1}, {self.ng}, 2), got {arr.shape}")
        flat = np.ascontiguousarray(arr.reshape((self.T - 1) * self.ng, 2), dtype=np.float64)
        rc = int(self.lib.ng_mp_set_ramp_asymmetric(self.ptr, flat.ctypes.data))
        if rc != 0:
            raise ValueError(f"ng_mp_set_ramp_asymmetric failed: rc={rc}")
        self.sc["ramp_dn_up"] = arr

    def set_bus_period_shunts(self, shunts: np.ndarray | None) -> None:
        """Set `[T, nb, 2]` = `[gs_pu, bs_pu]` in ORIGINAL bus order."""
        if shunts is None:
            rc = int(self.lib.ng_mp_set_bus_period_shunts(self.ptr, 0))
            if rc != 0:
                raise ValueError(f"ng_mp_set_bus_period_shunts(NULL) failed: rc={rc}")
            self.sc["bus_period_shunts"] = None
            return
        arr = np.asarray(shunts, dtype=np.float64)
        if arr.shape != (self.T, self.nb, 2):
            raise ValueError(f"bus_period_shunts must have shape ({self.T}, {self.nb}, 2), got {arr.shape}")
        ranked = np.ascontiguousarray(arr[:, self.order, :].reshape(self.T * self.nb, 2), dtype=np.float64)
        rc = int(self.lib.ng_mp_set_bus_period_shunts(self.ptr, ranked.ctypes.data))
        if rc != 0:
            raise ValueError(f"ng_mp_set_bus_period_shunts failed: rc={rc}")
        self.sc["bus_period_shunts"] = arr.copy()

    def set_lines_period(self, lines_t: np.ndarray | None) -> None:
        """Set `[T, ne, 9]` branch admittance/rate rows in ORIGINAL branch order."""
        if lines_t is None:
            rc = int(self.lib.ng_mp_set_lines_period(self.ptr, 0))
            if rc != 0:
                raise ValueError(f"ng_mp_set_lines_period(NULL) failed: rc={rc}")
            self.sc["lines_period"] = None
            return
        arr = np.ascontiguousarray(lines_t, dtype=np.float64)
        if arr.shape != (self.T, self.ne, 9):
            raise ValueError(f"lines_period must have shape ({self.T}, {self.ne}, 9), got {arr.shape}")
        flat = np.ascontiguousarray(arr.reshape(self.T * self.ne, 9), dtype=np.float64)
        rc = int(self.lib.ng_mp_set_lines_period(self.ptr, flat.ctypes.data))
        if rc != 0:
            raise ValueError(f"ng_mp_set_lines_period failed: rc={rc}")
        self.sc["lines_period"] = arr

    def set_bus_pq_tcrp(self, cfg: BusPqTcrpConfig | Sequence[BusPqTcrpConfig] | np.ndarray | None) -> None:
        """Configure elastic bus P/Q mismatch slacks per period (original bus order)."""
        if cfg is None or (isinstance(cfg, BusPqTcrpConfig) and not cfg.enabled):
            rc = int(self.lib.ng_mp_set_bus_pq_soft(self.ptr, 0))
            if rc != 0:
                raise ValueError(f"ng_mp_set_bus_pq_soft(NULL) failed: rc={rc}")
            self.has_bus_pq_soft = False
            self.sc["bus_pq_tcrp"] = None
            return
        if isinstance(cfg, BusPqTcrpConfig):
            arr = cfg.to_mp_solver_array(self.g, self.dt_t)
        elif isinstance(cfg, np.ndarray):
            arr = np.asarray(cfg, dtype=np.float64)
            if arr.shape != (self.T, self.nb, 6):
                raise ValueError(f"bus_pq_tcrp array must have shape ({self.T}, {self.nb}, 6), got {arr.shape}")
        else:
            if len(cfg) != self.T:
                raise ValueError(f"bus_pq_tcrp sequence length {len(cfg)} != T={self.T}")
            arr = np.stack([c.to_solver_array(self.g) for c in cfg], axis=0)
        ranked = np.ascontiguousarray(arr[:, self.order, :].reshape(self.T * self.nb, 6), dtype=np.float64)
        rc = int(self.lib.ng_mp_set_bus_pq_soft(self.ptr, ranked.ctypes.data))
        if rc != 0:
            raise ValueError(f"ng_mp_set_bus_pq_soft failed: rc={rc}")
        self.has_bus_pq_soft = True
        self.sc["bus_pq_tcrp"] = arr

    def set_thermal_tcrp(self, cfg: ThermalTcrpConfig | Sequence[ThermalTcrpConfig] | np.ndarray | None) -> None:
        """Configure 2-tier elastic thermal TCRP slacks per period (original branch order)."""
        if cfg is None or (isinstance(cfg, ThermalTcrpConfig) and not cfg.enabled):
            rc = int(self.lib.ng_mp_set_thermal_soft(self.ptr, 0))
            if rc != 0:
                raise ValueError(f"ng_mp_set_thermal_soft(NULL) failed: rc={rc}")
            self.has_thermal_soft = False
            self.sc["thermal_tcrp"] = None
            return
        if isinstance(cfg, ThermalTcrpConfig):
            base = cfg.to_solver_array(self.g)
            arr = np.empty((self.T, self.ne, 3), dtype=np.float64)
            for t in range(self.T):
                arr[t, :, 0] = base[:, 0]
                arr[t, :, 1] = np.where(np.isfinite(base[:, 1]), base[:, 1] * self.dt_t[t], np.inf)
                arr[t, :, 2] = np.where(np.isfinite(base[:, 2]), base[:, 2] * self.dt_t[t], np.inf)
        elif isinstance(cfg, np.ndarray):
            arr = np.asarray(cfg, dtype=np.float64)
            if arr.shape != (self.T, self.ne, 3):
                raise ValueError(f"thermal_tcrp array must have shape ({self.T}, {self.ne}, 3), got {arr.shape}")
        else:
            if len(cfg) != self.T:
                raise ValueError(f"thermal_tcrp sequence length {len(cfg)} != T={self.T}")
            arr = np.stack([c.to_solver_array(self.g) for c in cfg], axis=0)
        flat = np.ascontiguousarray(arr.reshape(self.T * self.ne, 3), dtype=np.float64)
        rc = int(self.lib.ng_mp_set_thermal_soft(self.ptr, flat.ctypes.data))
        if rc != 0:
            raise ValueError(f"ng_mp_set_thermal_soft failed: rc={rc}")
        self.has_thermal_soft = True
        self.sc["thermal_tcrp"] = arr

    def set_hvdc(self, hvdc: HvdcConfig | None) -> None:
        """Configure or clear native HVDC links across all T periods."""
        if hvdc is None or hvdc.n_dc == 0:
            rc = int(self.lib.ng_mp_set_hvdc(self.ptr, 0, 0, 0))
            if rc != 0:
                raise ValueError(f"ng_mp_set_hvdc(0) failed: rc={rc}")
            self.hvdc = None
            self.sc["hvdc"] = None
            return
        dc_ends, dc_params = hvdc.to_solver_arrays(self.rank, self.g.cost_scale)
        rc = int(self.lib.ng_mp_set_hvdc(self.ptr, hvdc.n_dc, dc_ends.ctypes.data, dc_params.ctypes.data))
        if rc != 0:
            raise ValueError(f"ng_mp_set_hvdc failed: rc={rc}")
        self.hvdc = hvdc
        self.sc["hvdc"] = hvdc

    def set_energy_windows(self, cfg: EnergyWindowConfig | None) -> None:
        """Configure or clear bordered multi-interval energy windows."""
        if cfg is None or cfg.n_win == 0:
            rc = int(self.lib.ng_mp_set_energy_windows(self.ptr, 0, 0, 0))
            if rc != 0:
                raise ValueError(f"ng_mp_set_energy_windows(0) failed: rc={rc}")
            self.energy_windows = None
            self.sc["energy_windows"] = None
            return
        meta, spec = cfg.to_solver_arrays(self.g.cost_scale)
        rc = int(self.lib.ng_mp_set_energy_windows(self.ptr, cfg.n_win, meta.ctypes.data, spec.ctypes.data))
        if rc != 0:
            raise ValueError(f"ng_mp_set_energy_windows failed: rc={rc}")
        self.energy_windows = cfg
        self.sc["energy_windows"] = cfg

    def _initial_point(self):
        g = self.g
        T, nb, ne, ng, ns, nr = self.T, self.nb, self.ne, self.ng, self.ns, self.n_ramp
        pd_t, qd_t = self.sc["pd_t"], self.sc["qd_t"]
        bounds = self.sc["bounds"]
        bess = (
            np.asarray(self.sc["bess"], dtype=np.float64)
            if self.sc.get("bess") is not None
            else np.zeros((0, 11), dtype=np.float64)
        )
        gen_pb = self.sc.get("gen_period_bounds")

        log_tap = np.ascontiguousarray(np.log(g.tap_ratio), dtype=np.float64)
        shift = _wrap_shift_rad(g.shift_rad)
        vm_r = np.ones(nb, dtype=np.float64)
        va_r = np.zeros(nb, dtype=np.float64)
        slack_r = int(self.rank[int(g.slack_idx[0])])
        rc_ts = int(self.lib.ng_mp_transformer_start(self.ptr, log_tap, shift, slack_r, vm_r, va_r))
        if rc_ts != 0 or not (np.isfinite(vm_r).all() and np.isfinite(va_r).all() and (vm_r > 0.0).all()):
            vm_r[:] = 1.0
            va_r[:] = 0.0

        load = np.empty((T * nb, 2), dtype=np.float64)
        bus = np.zeros((T * nb, 6), dtype=np.float64)
        gen = np.zeros((T * ng, 4), dtype=np.float64)
        thermal = np.zeros((T * ne, 2), dtype=np.float64)
        ang_lim = np.zeros((T * ne, 3), dtype=np.float64)
        bess_st = np.zeros((max(T * ns, 1), 7), dtype=np.float64)
        nu_ramp = np.zeros(max((T - 1) * nr, 1), dtype=np.float64)

        for t in range(T):
            load[t * nb : (t + 1) * nb, 0] = pd_t[t][self.order]
            load[t * nb : (t + 1) * nb, 1] = qd_t[t][self.order]
            bus[t * nb : (t + 1) * nb, 0] = vm_r
            bus[t * nb : (t + 1) * nb, 1] = va_r
            bus[t * nb : (t + 1) * nb, 2] = -0.3 * float(self.dt_t[t])
            if gen_pb is not None:
                lower = gen_pb[t, :, 0]
                upper = gen_pb[t, :, 1]
                qlo = gen_pb[t, :, 2]
                qhi = gen_pb[t, :, 3]
            else:
                lower = g.pg_min
                upper = g.pg_max
                qlo = g.qg_min
                qhi = g.qg_max
            cap = upper - lower
            cap_sum = max(float(cap.sum()), 1e-9)
            frac = float(np.clip((1.02 * float(pd_t[t].sum()) - float(lower.sum())) / cap_sum, 0.05, 0.95))
            gen[t * ng : (t + 1) * ng, 0] = lower + cap * frac
            gen[t * ng : (t + 1) * ng, 1] = np.clip(0.0, qlo, qhi)
            ang_lim[t * ne : (t + 1) * ne, :2] = bounds
            if ns > 0:
                bess_st[t * ns : (t + 1) * ns, 0] = 0.05 * bess[:, 1]
                bess_st[t * ns : (t + 1) * ns, 1] = 0.05 * bess[:, 2]
                bess_st[t * ns : (t + 1) * ns, 2] = bess[:, 5]
        return load, bus, gen, thermal, ang_lim, bess_st, nu_ramp

    def _pack_warm_start(self, ws: dict[str, np.ndarray]):
        load, bus, gen, thermal, ang_lim, bess_st, nu_ramp = self._initial_point()
        T, nb, ne, ng, ns, nr = self.T, self.nb, self.ne, self.ng, self.ns, self.n_ramp
        bus_3 = bus.reshape(T, nb, 6)
        for col, key in ((0, "vm"), (1, "va"), (2, "lp"), (3, "lq"), (4, "mu_v"), (5, "mu_a")):
            if key in ws and ws[key] is not None:
                bus_3[:, :, col] = np.asarray(ws[key], dtype=np.float64)[:, self.order]
        gen_3 = gen.reshape(T, ng, 4)
        for col, key in ((0, "pg"), (1, "qg"), (2, "mu_pg"), (3, "mu_qg")):
            if key in ws and ws[key] is not None:
                gen_3[:, :, col] = np.asarray(ws[key], dtype=np.float64)
        if "mu_th" in ws and ws["mu_th"] is not None:
            thermal[:] = np.asarray(ws["mu_th"], dtype=np.float64).reshape(T * ne, 2)
        if "mu_ang" in ws and ws["mu_ang"] is not None:
            ang_lim.reshape(T, ne, 3)[:, :, 2] = np.asarray(ws["mu_ang"], dtype=np.float64)
        if ns > 0:
            bs_3 = bess_st[: T * ns].reshape(T, ns, 7)
            for col, key in ((0, "pc"), (1, "pd"), (2, "soc"), (3, "gamma"), (4, "mu_pc"), (5, "mu_pd"), (6, "mu_e")):
                if key in ws and ws[key] is not None:
                    bs_3[:, :, col] = np.asarray(ws[key], dtype=np.float64)
        if nr > 0 and T > 1 and "nu_ramp" in ws and ws["nu_ramp"] is not None:
            nr_in = np.asarray(ws["nu_ramp"], dtype=np.float64)
            if nr_in.size == (T - 1) * nr:
                nu_ramp[: (T - 1) * nr] = nr_in.reshape(-1)
        hvdc_ws = None
        if self.hvdc is not None and self.hvdc.n_dc > 0 and "hvdc_sol" in ws and ws["hvdc_sol"] is not None:
            hvdc_ws = np.ascontiguousarray(ws["hvdc_sol"], dtype=np.float64).reshape(T * self.hvdc.n_dc, 6)
        return (load, bus, gen, thermal, ang_lim, bess_st, nu_ramp), hvdc_ws

    def solve(
        self,
        *,
        tol: float = 1e-6,
        max_steps: int = 240,
        push: float = 0.2,
        warm_start: dict[str, np.ndarray] | None = None,
        time_limit_s: float | None = None,
        allow_cold_fallback: bool = True,
        max_recovery_steps: int | None = None,
    ) -> dict[str, Any]:
        t0 = perf_counter()
        g = self.g
        T, nb, ne, ng, ns, nr = self.T, self.nb, self.ne, self.ng, self.ns, self.n_ramp
        n_dc = self.hvdc.n_dc if (self.hvdc is not None and self.hvdc.n_dc > 0) else 0
        n_win = self.energy_windows.n_win if (self.energy_windows is not None and self.energy_windows.n_win > 0) else 0
        has_quad_cost = bool((g.c2 > 0.0).any())
        warm_stage = (warm_start is None) and (nb >= 200 and T >= 2)
        warm_state = None
        warm_hvdc = None
        anchor_mode = False

        if warm_start is not None:
            warm_state, warm_hvdc = self._pack_warm_start(warm_start)
        elif warm_stage:
            load_w, bus_w, gen_w, th_w, ang_w, bess_w, nu_w = self._initial_point()
            if has_quad_cost or nb < 1000:
                ok_cnt = int(
                    self.lib.ng_mp_warmstart_decoupled(self.ptr, load_w, bus_w, gen_w, th_w, ang_w, 1e-3, 180)
                )
                warm_ok = (ok_cnt == T)
            else:
                anchor_mode = True
                ok_anc = int(
                    self.lib.ng_mp_solve_anchor(self.ptr, T // 2, load_w, bus_w, gen_w, th_w, ang_w, 1e-6, 240)
                )
                warm_ok = (ok_anc == 1)
            if warm_ok:
                if ns > 0:
                    bus_3 = bus_w.reshape(T, nb, 6)
                    bess_ranked_bus = self.rank[self.sc["bess"][:, 0].astype(np.int64)]
                    bess_3 = bess_w[: T * ns].reshape(T, ns, 7)
                    for t in range(T):
                        bess_3[t, :, 3] = -bus_3[t, bess_ranked_bus, 2]
                warm_state = (load_w, bus_w, gen_w, th_w, ang_w, bess_w, nu_w)

        rec_steps = max(max_steps, 400) if max_recovery_steps is None else max(max_steps, int(max_recovery_steps))
        attempts = []
        if warm_state is not None:
            if anchor_mode:
                attempts.append((1, 0.20, True, max(max_steps, 550)))
                attempts.append((0, 0.12, True, max_steps))
            else:
                attempts.append((0, min(0.08, push), True, max_steps))
                attempts.append((1, min(0.12, push), True, rec_steps))
        if allow_cold_fallback or warm_state is None:
            attempts.append((0, push, False, max_steps))
            attempts.append((1, push, False, rec_steps))

        last_audit: dict[str, Any] = dict(ok=False, kkt=float("inf"))
        last_sol: dict[str, Any] | None = None
        last_iters = -1
        reject_reason = ""

        for att_idx, (rec, use_push, use_warm, use_steps) in enumerate(attempts):
            if time_limit_s is not None:
                elapsed_s = perf_counter() - t0
                if elapsed_s >= (0.70 if att_idx > 0 else 1.0) * time_limit_s:
                    reject_reason = f"mp_time_limit:{elapsed_s:.1f}s/{time_limit_s:.1f}s"
                    break
            if use_warm and warm_state is not None:
                load, bus, gen, thermal, ang_lim, bess_st, nu_ramp = [a.copy() for a in warm_state]
                if n_dc > 0 and warm_hvdc is not None:
                    self.lib.ng_mp_set_hvdc_state(self.ptr, warm_hvdc.ctypes.data)
            else:
                load, bus, gen, thermal, ang_lim, bess_st, nu_ramp = self._initial_point()
                if n_dc > 0 and self.hvdc is not None:
                    init_dc = np.ascontiguousarray(np.tile(self.hvdc.initial_state(), (T, 1)), dtype=np.float64)
                    self.lib.ng_mp_set_hvdc_state(self.ptr, init_dc.ctypes.data)
            trace = np.full(use_steps + 1, np.nan, dtype=np.float64)
            if time_limit_s is not None:
                rem_dl = max(0.5, float(time_limit_s) - (perf_counter() - t0))
                self.lib.ng_mp_set_deadline_s(self.ptr, rem_dl)
            else:
                self.lib.ng_mp_set_deadline_s(self.ptr, 0.0)
            iters = int(
                self.lib.ng_mp_solve(
                    self.ptr,
                    load,
                    bus,
                    gen,
                    thermal,
                    ang_lim,
                    bess_st.ctypes.data if ns > 0 else 0,
                    nu_ramp.ctypes.data if (nr > 0 and T > 1) else 0,
                    use_steps,
                    1e-6,
                    tol,
                    use_push,
                    trace,
                    rec,
                )
            )
            last_iters = iters
            if iters < 0:
                valid_tr = trace[np.isfinite(trace)]
                tr_init = float(valid_tr[0]) if valid_tr.size > 0 else float("inf")
                tr_end = float(valid_tr[-1]) if valid_tr.size > 0 else float("inf")
                reject_reason = f"ipm_failed:att={att_idx},rec={rec},warm={use_warm},tr={tr_init:.2e}->{tr_end:.2e}"
                # Residual-progress early-exit: if warm attempt stalled with no progress and burned >35% budget, stop
                if (
                    time_limit_s is not None
                    and (perf_counter() - t0) >= 0.35 * time_limit_s
                    and not (use_warm and allow_cold_fallback)
                    and tr_end > 0.5 * tr_init
                    and tr_end > 1e-2
                ):
                    reject_reason = f"stalled_early_exit:{reject_reason}"
                    break
                continue

            bus_3 = bus.reshape(T, nb, 6)[:, self.rank, :]
            gen_3 = gen.reshape(T, ng, 4)
            th_3 = thermal.reshape(T, ne, 2)
            ang_3 = ang_lim.reshape(T, ne, 3)[:, :, 2]
            if ns > 0:
                bs_3 = bess_st[: T * ns].reshape(T, ns, 7)
                pc, pd_o, soc, gamma, mu_pc, mu_pd, mu_e = [bs_3[:, :, k].copy() for k in range(7)]
            else:
                pc = pd_o = soc = gamma = mu_pc = mu_pd = mu_e = np.zeros((T, 0), dtype=np.float64)
            nu_2 = nu_ramp[: max(T - 1, 0) * nr].reshape(max(T - 1, 0), nr).copy() if nr > 0 else np.zeros((max(T - 1, 0), 0))

            sol: dict[str, Any] = dict(
                vm=bus_3[:, :, 0].copy(),
                va=bus_3[:, :, 1].copy(),
                lp=bus_3[:, :, 2].copy(),
                lq=bus_3[:, :, 3].copy(),
                mu_v=bus_3[:, :, 4].copy(),
                mu_a=bus_3[:, :, 5].copy(),
                pg=gen_3[:, :, 0].copy(),
                qg=gen_3[:, :, 1].copy(),
                mu_pg=gen_3[:, :, 2].copy(),
                mu_qg=gen_3[:, :, 3].copy(),
                mu_th=th_3.copy(),
                mu_ang=ang_3.copy(),
                pc=pc,
                pd=pd_o,
                soc=soc,
                gamma=gamma,
                mu_pc=mu_pc,
                mu_pd=mu_pd,
                mu_e=mu_e,
                nu_ramp=nu_2,
            )
            if self.has_bus_pq_soft:
                pq_r = np.zeros((T * nb, 16), dtype=np.float64)
                self.lib.ng_mp_get_bus_pq_slacks(self.ptr, pq_r)
                pq_u = np.ascontiguousarray(pq_r.reshape(T, nb, 16)[:, self.rank, :], dtype=np.float64)
                sol["bus_pq_slacks"] = pq_u
                sol["bus_p_mismatch"] = (pq_u[:, :, 0] + pq_u[:, :, 1] - pq_u[:, :, 2] - pq_u[:, :, 3]).copy()
                sol["bus_q_mismatch"] = (pq_u[:, :, 8] + pq_u[:, :, 9] - pq_u[:, :, 10] - pq_u[:, :, 11]).copy()
            if self.has_thermal_soft:
                th_sl = np.zeros((T * ne, 4), dtype=np.float64)
                self.lib.ng_mp_get_thermal_slacks(self.ptr, th_sl)
                sol["thermal_slacks"] = th_sl.reshape(T, ne, 4).copy()
            if n_dc > 0:
                dc_out = np.zeros((T * n_dc, 6), dtype=np.float64)
                self.lib.ng_mp_get_hvdc_state(self.ptr, dc_out)
                sol["hvdc_sol"] = dc_out.reshape(T, n_dc, 6).copy()
            if n_win > 0:
                ew_out = np.zeros((n_win, 4), dtype=np.float64)
                self.lib.ng_mp_get_energy_window_state(self.ptr, ew_out)
                sol["energy_windows"] = ew_out.copy()

            audit = verify_mp_kkt(self.sc, sol)
            last_sol = sol
            last_audit = audit
            if audit["ok"]:
                return dict(
                    ok=True,
                    converged=True,
                    iters=iters,
                    wall_ms=(perf_counter() - t0) * 1000.0,
                    sol=sol,
                    audit=audit,
                    reject_reason="",
                )
            reject_reason = f"kkt_audit_failed:att={att_idx},kkt={audit.get('kkt', float('inf')):.2e}"

        return dict(
            ok=False,
            converged=(last_iters >= 0),
            iters=last_iters,
            wall_ms=(perf_counter() - t0) * 1000.0,
            sol=last_sol,
            audit=last_audit,
            reject_reason=reject_reason or "all_attempts_failed",
        )


# ============================================================================
# 5. AC-OTS Dual Sensitivity, SC-OTS Topology & Discrete Control Helpers
# ============================================================================


class OtsAnalyzer:
    """Pure-Rust Tarjan bridge filter, O(|E|) exact AC KKT dual switching sensitivity,
    and N-1 SC-OTS topology checker."""

    def __init__(self, grid: Grid):
        self.grid = grid
        self.lib = get_library()
        self.ends = np.ascontiguousarray(np.column_stack((grid.f_idx, grid.t_idx)), dtype=np.uintp)
        self.lines = np.ascontiguousarray(
            np.column_stack(
                (
                    grid.Gff, grid.Bff, grid.Gft, grid.Bft, grid.Gtt, grid.Btt, grid.Gtf, grid.Btf,
                    np.where(grid.has_rate_mask, grid.rate_a_sq, np.inf),
                )
            ),
            dtype=np.float64,
        )

    def bridges(self, active_mask: np.ndarray | None = None) -> np.ndarray:
        return find_bridges(self.grid.nb, self.grid.f_idx, self.grid.t_idx, active_mask)

    def first_order_sensitivity(self, point: OpfPoint) -> dict[str, np.ndarray]:
        t0 = perf_counter()
        g = self.grid
        n, m, ng = g.nb, g.ne, g.ng
        vm, va, _, _ = np.split(point.x, [n, 2 * n, 2 * n + ng])
        mv, ma, _, _ = np.split(point.lam_x, [n, 2 * n, 2 * n + ng])
        lp, lq, mu = np.split(point.lam_g, [n, 2 * n])
        bus_sol = np.ascontiguousarray(np.column_stack((vm, va, lp, lq, mv, ma)), dtype=np.float64)
        th_sol = np.zeros((m, 2), dtype=np.float64)
        if int(g.has_rate_mask.sum()) > 0:
            th_sol[g.has_rate_mask] = mu.reshape(2, -1).T
        ang_dual = np.ascontiguousarray(point.angle, dtype=np.float64)
        out = np.zeros((m, 7), dtype=np.float64)
        rc = int(
            self.lib.ng_ots_first_order_sensitivity(
                n, m, self.ends, self.lines, bus_sol, th_sol, ang_dual, float(g.cost_scale), out
            )
        )
        if rc != 0:
            raise RuntimeError(f"ng_ots_first_order_sensitivity failed: rc={rc}")
        elapsed_us = (perf_counter() - t0) * 1e6
        return dict(
            g_p=out[:, 0].copy(),
            g_q=out[:, 1].copy(),
            g_pq=out[:, 2].copy(),
            g_therm=out[:, 3].copy(),
            g_ang=out[:, 4].copy(),
            g_adm=out[:, 5].copy(),
            g_full=out[:, 6].copy(),
            elapsed_us=elapsed_us,
        )

    def second_order_sensitivity(
        self, point: OpfPoint, demand: np.ndarray, bounds: np.ndarray
    ) -> dict[str, Any]:
        """Local load responses and cost curvature for line admittance scaling.

        Derivatives use per-unit demand. The price is marginal cost per
        unit of real demand. Divide d_lmp_d_p by base_mva squared for cost per MW
        squared and d_vm_d_q by base_mva for voltage per Mvar. Opening
        scores are local Taylor estimates under the current binding limits.
        d_cost_d_rate is the cost derivative per unit of extra MVA rating
        on the system base. Divide by base_mva for the cost per MVA.
        NaN marks a response that is undefined or nonunique, for example
        voltage on radial generators sharing Q through lossless transformers.
        """
        if not hasattr(self.lib, "ng_ots_second_order"):
            raise RuntimeError("second-order sensitivities require the native-hsl feature")
        g = self.grid
        model = _pack_hard_point(g, point, demand, bounds)
        nodes = np.empty((g.nb, 2))
        lines = np.empty((g.ne, 4))
        info = np.empty(4)
        args = (g.nb, g.ne, g.ng, *model[:5], g.cost_scale, *model[5:], nodes, lines, info)
        rating = np.full(g.ne, np.nan)
        if hasattr(self.lib, "ng_ots_second_order_with_rating"):
            rc = self.lib.ng_ots_second_order_with_rating(*args, rating)
        else:
            rc = self.lib.ng_ots_second_order(*args)
        if rc:
            reasons = {
                -1: "invalid AC network",
                -3: "the point fails hard AC optimality or feasibility checks",
                -4: "a weakly active limit makes the local derivative ambiguous",
                -5: "singular unshifted active-set KKT matrix",
                -6: "missing selected inverse entry",
            }
            raise ValueError(reasons.get(rc, f"second-order sensitivity failed ({rc})"))
        bridge = lines[:, 3].astype(bool)
        eligible = np.flatnonzero(~bridge & np.isfinite(lines[:, 2]))
        ranking = eligible[np.argsort(lines[eligible, 2], kind="stable")]
        return dict(
            d_lmp_d_p=nodes[:, 0].copy(), d_vm_d_q=nodes[:, 1].copy(),
            d_cost_d_rate=rating,
            g_adm=lines[:, 0].copy(), curvature=lines[:, 1].copy(),
            predicted_delta_cost=lines[:, 2].copy(), is_bridge=bridge, ranking=ranking,
            kkt=float(info[0]), dimension=int(info[1]),
            active_thermal=int(info[2]), active_angles=int(info[3]),
        )

    def check_scots_topology(self, open_edges: list[int] | np.ndarray) -> dict[str, Any]:
        open_arr = np.ascontiguousarray(open_edges, dtype=np.uintp)
        summary = np.zeros(5, dtype=np.uintp)
        rc = int(
            self.lib.ng_ots_check_scots_topology(
                self.grid.nb,
                self.grid.ne,
                self.ends,
                open_arr.ctypes.data if open_arr.size > 0 else 0,
                int(open_arr.size),
                summary,
            )
        )
        if rc != 0:
            raise RuntimeError(f"ng_ots_check_scots_topology failed: rc={rc}")
        return dict(
            connected=bool(summary[0]),
            num_components=int(summary[1]),
            opened_bridge=bool(summary[2]),
            n_new_bridges=int(summary[3]),
            two_edge_preserved=bool(summary[4]),
        )


class DiscreteControlHelper:
    """Pure-Rust Envelope Theorem sensitivities & admittance recomputation for OLTC/PST/shunts."""

    def __init__(self, grid: Grid):
        self.grid = grid
        self.lib = get_library()
        self.ends = np.ascontiguousarray(np.column_stack((grid.f_idx, grid.t_idx)), dtype=np.uintp)
        self.lines = np.ascontiguousarray(
            np.column_stack(
                (
                    grid.Gff, grid.Bff, grid.Gft, grid.Bft, grid.Gtt, grid.Btt, grid.Gtf, grid.Btf,
                    np.where(grid.has_rate_mask, grid.rate_a_sq, np.inf),
                )
            ),
            dtype=np.float64,
        )

    def sensitivities(self, point: OpfPoint) -> dict[str, np.ndarray]:
        g = self.grid
        n, m, ng = g.nb, g.ne, g.ng
        vm, va, _, _ = np.split(point.x, [n, 2 * n, 2 * n + ng])
        mv, ma, _, _ = np.split(point.lam_x, [n, 2 * n, 2 * n + ng])
        lp, lq, mu = np.split(point.lam_g, [n, 2 * n])
        bus_sol = np.ascontiguousarray(np.column_stack((vm, va, lp, lq, mv, ma)), dtype=np.float64)
        th_sol = np.zeros((m, 2), dtype=np.float64)
        if int(g.has_rate_mask.sum()) > 0:
            th_sol[g.has_rate_mask] = mu.reshape(2, -1).T
        taps = np.ascontiguousarray(g.tap_ratio, dtype=np.float64)
        dj_dtap = np.zeros(m, dtype=np.float64)
        dj_dphi = np.zeros(m, dtype=np.float64)
        dj_dbs = np.zeros(n, dtype=np.float64)
        dj_dgs = np.zeros(n, dtype=np.float64)
        rc = int(
            self.lib.ng_discrete_sensitivities_ex(
                n, m, self.ends, self.lines, taps, bus_sol, th_sol, float(g.cost_scale),
                dj_dtap.ctypes.data, dj_dphi.ctypes.data, dj_dbs.ctypes.data, dj_dgs.ctypes.data,
            )
        )
        if rc != 0:
            raise RuntimeError(f"ng_discrete_sensitivities_ex failed: rc={rc}")
        return dict(dj_dtap=dj_dtap, dj_dphi=dj_dphi, dj_dbs=dj_dbs, dj_dgs=dj_dgs)

    def recompute_admittance(
        self,
        tap_ratio: np.ndarray,
        shift_rad: np.ndarray,
    ) -> np.ndarray:
        g = self.grid
        m = g.ne
        out = np.zeros((m, 9), dtype=np.float64)
        rate_sq = np.ascontiguousarray(np.where(g.has_rate_mask, g.rate_a_sq, np.inf), dtype=np.float64)
        rc = int(
            self.lib.ng_discrete_recompute_admittance(
                m,
                np.ascontiguousarray(g.r_pu, dtype=np.float64),
                np.ascontiguousarray(g.x_pu, dtype=np.float64),
                np.ascontiguousarray(g.b_pu, dtype=np.float64),
                np.ascontiguousarray(tap_ratio, dtype=np.float64),
                np.ascontiguousarray(shift_rad, dtype=np.float64),
                rate_sq,
                out,
            )
        )
        if rc != 0:
            raise RuntimeError(f"ng_discrete_recompute_admittance failed: rc={rc}")
        return out


def exact_kkt_sensitivities(
    grid: Grid,
    point: OpfPoint,
    *,
    include_gs: bool = False,
) -> tuple[np.ndarray, ...]:
    """Drop-in pure-Rust Envelope Theorem sensitivities `(dJ*/dtap, dJ*/dphi, dJ*/dbs[, dJ*/dgs])`."""
    res = DiscreteControlHelper(grid).sensitivities(point)
    if include_gs:
        return res["dj_dtap"], res["dj_dphi"], res["dj_dbs"], res["dj_dgs"]
    return res["dj_dtap"], res["dj_dphi"], res["dj_dbs"]


def recompute_admittance_c3(
    g_sr: np.ndarray,
    b_sr: np.ndarray,
    b_ch: np.ndarray,
    g_fr: np.ndarray,
    b_fr: np.ndarray,
    g_to: np.ndarray,
    b_to: np.ndarray,
    tap_ratio: np.ndarray,
    shift_rad: np.ndarray,
    rate_sq: np.ndarray,
) -> np.ndarray:
    """Pure-Rust ARPA-E C3 asymmetric pi-branch admittance `[m, 9]` computation."""
    gsr = np.ascontiguousarray(g_sr, dtype=np.float64)
    m = int(gsr.size)
    out = np.zeros((m, 9), dtype=np.float64)
    if m == 0:
        return out
    rc = int(
        get_library().ng_discrete_recompute_admittance_c3(
            m,
            gsr,
            np.ascontiguousarray(b_sr, dtype=np.float64),
            np.ascontiguousarray(b_ch, dtype=np.float64),
            np.ascontiguousarray(g_fr, dtype=np.float64),
            np.ascontiguousarray(b_fr, dtype=np.float64),
            np.ascontiguousarray(g_to, dtype=np.float64),
            np.ascontiguousarray(b_to, dtype=np.float64),
            np.ascontiguousarray(tap_ratio, dtype=np.float64),
            np.ascontiguousarray(shift_rad, dtype=np.float64),
            np.ascontiguousarray(rate_sq, dtype=np.float64),
            out,
        )
    )
    if rc != 0:
        raise RuntimeError(f"ng_discrete_recompute_admittance_c3 failed: rc={rc}")
    return out


# ============================================================================
# 5B. Multi-Period C3 Discrete Control Sensitivity & Move Selection
#     (`native-grid-ots::c3_multi_period`)
# ============================================================================

C3_CONTROL_SHUNT = 0
C3_CONTROL_TAP = 1
C3_CONTROL_PHASE = 2


@dataclass
class C3ShuntSpecs:
    """Vectorized ARPA-E C3 switched-shunt specifications backed by a contiguous C-ABI struct array."""

    bus: np.ndarray
    gs_step: np.ndarray
    bs_step: np.ndarray
    step_lb: np.ndarray
    step_ub: np.ndarray

    @property
    def n_shunts(self) -> int:
        return int(len(self.bus))

    def to_ffi_array(self) -> np.ndarray:
        n = self.n_shunts
        arr = np.empty(n, dtype=C3_SHUNT_SPEC_DTYPE)
        if n > 0:
            arr["bus"] = np.asarray(self.bus, dtype=np.uintp)
            arr["gs_step"] = np.asarray(self.gs_step, dtype=np.float64)
            arr["bs_step"] = np.asarray(self.bs_step, dtype=np.float64)
            arr["step_lb"] = np.asarray(self.step_lb, dtype=np.int32)
            arr["step_ub"] = np.asarray(self.step_ub, dtype=np.int32)
        return np.ascontiguousarray(arr)


@dataclass
class C3TransformerSpecs:
    """Vectorized ARPA-E C3 transformer/phase-shifter specifications backed by a C-ABI struct array."""

    branch: np.ndarray
    g_sr: np.ndarray
    b_sr: np.ndarray
    b_ch: np.ndarray
    g_fr: np.ndarray
    b_fr: np.ndarray
    g_to: np.ndarray
    b_to: np.ndarray
    rate_sq: np.ndarray
    tau_min: np.ndarray
    tau_max: np.ndarray
    tau_step: np.ndarray
    phi_min: np.ndarray
    phi_max: np.ndarray
    phi_step: np.ndarray

    @property
    def n_xfr(self) -> int:
        return int(len(self.branch))

    def to_ffi_array(self) -> np.ndarray:
        n = self.n_xfr
        arr = np.empty(n, dtype=C3_XFR_SPEC_DTYPE)
        if n > 0:
            arr["branch"] = np.asarray(self.branch, dtype=np.uintp)
            arr["g_sr"] = np.asarray(self.g_sr, dtype=np.float64)
            arr["b_sr"] = np.asarray(self.b_sr, dtype=np.float64)
            arr["b_ch"] = np.asarray(self.b_ch, dtype=np.float64)
            arr["g_fr"] = np.asarray(self.g_fr, dtype=np.float64)
            arr["b_fr"] = np.asarray(self.b_fr, dtype=np.float64)
            arr["g_to"] = np.asarray(self.g_to, dtype=np.float64)
            arr["b_to"] = np.asarray(self.b_to, dtype=np.float64)
            arr["rate_sq"] = np.asarray(self.rate_sq, dtype=np.float64)
            arr["tau_min"] = np.asarray(self.tau_min, dtype=np.float64)
            arr["tau_max"] = np.asarray(self.tau_max, dtype=np.float64)
            arr["tau_step"] = np.asarray(self.tau_step, dtype=np.float64)
            arr["phi_min"] = np.asarray(self.phi_min, dtype=np.float64)
            arr["phi_max"] = np.asarray(self.phi_max, dtype=np.float64)
            arr["phi_step"] = np.asarray(self.phi_step, dtype=np.float64)
        return np.ascontiguousarray(arr)


@dataclass(frozen=True)
class C3DiscreteControlConfig:
    """Configuration for multi-period C3 discrete candidate ranking & greedy batch selection."""

    min_predicted_gain: float = 1e-2
    max_shunt_step_delta: int = 1
    cont_tap_step: float = 0.01
    max_tap_lattice_steps: int = 1
    cont_phi_step: float = 0.02
    max_phi_lattice_steps: int = 1
    top_k_global: int = 0
    top_k_per_period: int = 0
    max_shunts_per_bus: int = 0
    max_bus_delta_bs: float = 0.0
    gradient_scaled_continuous_steps: bool = False
    enable_shunts: bool = True
    enable_taps: bool = True
    enable_phases: bool = True
    n_threads: int = 0

    def to_ffi_struct(self) -> NgC3DiscreteConfig:
        return NgC3DiscreteConfig(
            min_predicted_gain=float(self.min_predicted_gain),
            cont_tap_step=float(self.cont_tap_step),
            cont_phi_step=float(self.cont_phi_step),
            max_bus_delta_bs=float(self.max_bus_delta_bs),
            top_k_global=int(self.top_k_global),
            top_k_per_period=int(self.top_k_per_period),
            max_shunts_per_bus=int(self.max_shunts_per_bus),
            n_threads=int(self.n_threads),
            max_shunt_step_delta=int(self.max_shunt_step_delta),
            max_tap_lattice_steps=int(self.max_tap_lattice_steps),
            max_phi_lattice_steps=int(self.max_phi_lattice_steps),
            gradient_scaled_continuous_steps=1 if self.gradient_scaled_continuous_steps else 0,
            enable_shunts=1 if self.enable_shunts else 0,
            enable_taps=1 if self.enable_taps else 0,
            enable_phases=1 if self.enable_phases else 0,
        )


def _normalize_cost_scales(cost_scales: float | np.ndarray | Sequence[float], T: int) -> np.ndarray:
    if np.ndim(cost_scales) == 0:
        return np.array([float(cost_scales)], dtype=np.float64)
    arr = np.ascontiguousarray(cost_scales, dtype=np.float64)
    if arr.size not in (1, T):
        raise ValueError(f"cost_scales must have length 1 or T={T}, got {arr.size}")
    return arr


def _pack_shunts_and_xfrs(
    T: int,
    shunts: C3ShuntSpecs | np.ndarray | None,
    shunt_steps_t: np.ndarray | None,
    transformers: C3TransformerSpecs | np.ndarray | None,
    xfr_tau_t: np.ndarray | None,
    xfr_phi_t: np.ndarray | None,
    xfr_active_t: np.ndarray | None,
):
    if shunts is None:
        n_sh = 0
        sh_arr = None
        steps_a = None
    else:
        sh_arr = (
            shunts.to_ffi_array()
            if isinstance(shunts, C3ShuntSpecs)
            else np.ascontiguousarray(shunts, dtype=C3_SHUNT_SPEC_DTYPE)
        )
        n_sh = int(sh_arr.size)
        if n_sh > 0:
            if shunt_steps_t is None:
                raise ValueError("shunt_steps_t is required when shunts is provided")
            steps_a = np.ascontiguousarray(shunt_steps_t, dtype=np.int32)
            if steps_a.shape != (T, n_sh):
                raise ValueError(f"shunt_steps_t must have shape ({T}, {n_sh}), got {steps_a.shape}")
        else:
            steps_a = None

    if transformers is None:
        n_xfr = 0
        xf_arr = None
        tau_a = None
        phi_a = None
        act_a = None
    else:
        xf_arr = (
            transformers.to_ffi_array()
            if isinstance(transformers, C3TransformerSpecs)
            else np.ascontiguousarray(transformers, dtype=C3_XFR_SPEC_DTYPE)
        )
        n_xfr = int(xf_arr.size)
        if n_xfr > 0:
            if xfr_tau_t is None or xfr_phi_t is None:
                raise ValueError("xfr_tau_t and xfr_phi_t are required when transformers is provided")
            tau_a = np.ascontiguousarray(xfr_tau_t, dtype=np.float64)
            phi_a = np.ascontiguousarray(xfr_phi_t, dtype=np.float64)
            if tau_a.shape != (T, n_xfr) or phi_a.shape != (T, n_xfr):
                raise ValueError(f"xfr_tau_t/xfr_phi_t must have shape ({T}, {n_xfr})")
            if xfr_active_t is not None:
                act_a = np.ascontiguousarray(xfr_active_t, dtype=np.uint8)
                if act_a.shape != (T, n_xfr):
                    raise ValueError(f"xfr_active_t must have shape ({T}, {n_xfr}), got {act_a.shape}")
            else:
                act_a = None
        else:
            tau_a = phi_a = act_a = None
    return n_sh, sh_arr, steps_a, n_xfr, xf_arr, tau_a, phi_a, act_a


def compute_multi_period_sensitivities(
    ends: np.ndarray,
    lines: np.ndarray,
    tap_ratio: np.ndarray,
    bus_sol: np.ndarray,
    thermal_sol: np.ndarray,
    cost_scales: float | np.ndarray | Sequence[float],
    *,
    n_threads: int = 0,
) -> dict[str, np.ndarray]:
    """Compute exact parallel O(T*(|V|+|E|)) KKT Envelope Theorem sensitivities across `T` periods.

    - `ends`: `(M, 2)` original bus endpoints
    - `lines`: `(M, 9)` shared OR `(T, M, 9)` per-period branch admittances
    - `tap_ratio`: `(M,)` shared OR `(T, M)` per-period tap ratios
    - `bus_sol`: `(T, N, 6)` `[vm, va, lp, lq, mv, ma]`
    - `thermal_sol`: `(T, M, 2)` `[mu_sf, mu_st]`
    - `cost_scales`: positive float or `(T,)` per-period positive cost scales
    Returns `{"dj_dtap": (T, M), "dj_dphi": (T, M), "dj_dbs": (T, N), "dj_dgs": (T, N)}`.
    """
    ends_a = np.ascontiguousarray(ends, dtype=np.uintp)
    bs = np.ascontiguousarray(bus_sol, dtype=np.float64)
    th = np.ascontiguousarray(thermal_sol, dtype=np.float64)
    if bs.ndim != 3 or bs.shape[2] != 6:
        raise ValueError(f"bus_sol must have shape (T, N, 6), got {bs.shape}")
    T, N = int(bs.shape[0]), int(bs.shape[1])
    M = int(ends_a.shape[0])
    if ends_a.ndim != 2 or ends_a.shape[1] != 2:
        raise ValueError(f"ends must have shape (M, 2), got {ends_a.shape}")
    if th.shape != (T, M, 2):
        raise ValueError(f"thermal_sol must have shape ({T}, {M}, 2), got {th.shape}")

    ln = np.ascontiguousarray(lines, dtype=np.float64)
    if ln.shape == (M, 9):
        lines_pp = 0
    elif ln.shape == (T, M, 9):
        lines_pp = 1
    else:
        raise ValueError(f"lines must have shape ({M}, 9) or ({T}, {M}, 9), got {ln.shape}")

    tp = np.ascontiguousarray(tap_ratio, dtype=np.float64)
    if tp.shape == (M,):
        tap_pp = 0
    elif tp.shape == (T, M):
        tap_pp = 1
    else:
        raise ValueError(f"tap_ratio must have shape ({M},) or ({T}, {M}), got {tp.shape}")

    cs = _normalize_cost_scales(cost_scales, T)
    dj_dtap = np.zeros((T, M), dtype=np.float64)
    dj_dphi = np.zeros((T, M), dtype=np.float64)
    dj_dbs = np.zeros((T, N), dtype=np.float64)
    dj_dgs = np.zeros((T, N), dtype=np.float64)

    rc = int(
        get_library().ng_ots_mp_sensitivities(
            T, N, M,
            ends_a.ctypes.data if M > 0 else 0,
            ln.ctypes.data if ln.size > 0 else 0,
            lines_pp,
            tp.ctypes.data if tp.size > 0 else 0,
            tap_pp,
            bs.ctypes.data if bs.size > 0 else 0,
            th.ctypes.data if th.size > 0 else 0,
            cs.ctypes.data,
            int(cs.size),
            int(n_threads),
            dj_dtap.ctypes.data if dj_dtap.size > 0 else 0,
            dj_dphi.ctypes.data if dj_dphi.size > 0 else 0,
            dj_dbs.ctypes.data if dj_dbs.size > 0 else 0,
            dj_dgs.ctypes.data if dj_dgs.size > 0 else 0,
        )
    )
    if rc != 0:
        raise RuntimeError(f"ng_ots_mp_sensitivities failed: rc={rc}")
    return dict(dj_dtap=dj_dtap, dj_dphi=dj_dphi, dj_dbs=dj_dbs, dj_dgs=dj_dgs)


def assemble_multi_period_bus_shunts(
    num_buses: int,
    shunts: C3ShuntSpecs | np.ndarray,
    shunt_steps_t: np.ndarray,
    *,
    base_bus_shunts: np.ndarray | None = None,
    n_threads: int = 0,
) -> np.ndarray:
    """Assemble period-major bus shunts `(T, N, 2)` (`[gs_pu, bs_pu]`) in parallel from C3 shunt steps."""
    sh_arr = (
        shunts.to_ffi_array()
        if isinstance(shunts, C3ShuntSpecs)
        else np.ascontiguousarray(shunts, dtype=C3_SHUNT_SPEC_DTYPE)
    )
    steps_a = np.ascontiguousarray(shunt_steps_t, dtype=np.int32)
    if steps_a.ndim != 2:
        raise ValueError(f"shunt_steps_t must have shape (T, n_sh), got {steps_a.shape}")
    T, n_sh = int(steps_a.shape[0]), int(steps_a.shape[1])
    if sh_arr.size != n_sh:
        raise ValueError(f"shunts count {sh_arr.size} != shunt_steps_t.shape[1] {n_sh}")
    N = int(num_buses)
    base_a = None
    if base_bus_shunts is not None:
        base_a = np.ascontiguousarray(base_bus_shunts, dtype=np.float64)
        if base_a.shape != (N, 2):
            raise ValueError(f"base_bus_shunts must have shape ({N}, 2), got {base_a.shape}")
    out = np.zeros((T, N, 2), dtype=np.float64)
    rc = int(
        get_library().ng_ots_mp_assemble_bus_shunts(
            T, N,
            base_a.ctypes.data if base_a is not None else 0,
            n_sh,
            sh_arr.ctypes.data if n_sh > 0 else 0,
            steps_a.ctypes.data if steps_a.size > 0 else 0,
            int(n_threads),
            out.ctypes.data if out.size > 0 else 0,
        )
    )
    if rc != 0:
        raise RuntimeError(f"ng_ots_mp_assemble_bus_shunts failed: rc={rc}")
    return out


def recompute_multi_period_admittance_c3(
    base_lines: np.ndarray,
    transformers: C3TransformerSpecs | np.ndarray,
    xfr_tau_t: np.ndarray,
    xfr_phi_t: np.ndarray,
    *,
    xfr_active_t: np.ndarray | None = None,
    n_threads: int = 0,
) -> np.ndarray:
    """Recompute exact C3 asymmetric pi-model admittance rows `(T, M, 9)` across all `T` periods in parallel."""
    bl = np.ascontiguousarray(base_lines, dtype=np.float64)
    if bl.ndim != 2 or bl.shape[1] != 9:
        raise ValueError(f"base_lines must have shape (M, 9), got {bl.shape}")
    M = int(bl.shape[0])
    xf_arr = (
        transformers.to_ffi_array()
        if isinstance(transformers, C3TransformerSpecs)
        else np.ascontiguousarray(transformers, dtype=C3_XFR_SPEC_DTYPE)
    )
    tau_a = np.ascontiguousarray(xfr_tau_t, dtype=np.float64)
    phi_a = np.ascontiguousarray(xfr_phi_t, dtype=np.float64)
    if tau_a.ndim != 2 or phi_a.shape != tau_a.shape:
        raise ValueError(f"xfr_tau_t and xfr_phi_t must have identical shape (T, n_xfr)")
    T, n_xfr = int(tau_a.shape[0]), int(tau_a.shape[1])
    if xf_arr.size != n_xfr:
        raise ValueError(f"transformers count {xf_arr.size} != xfr_tau_t.shape[1] {n_xfr}")
    act_a = None
    if xfr_active_t is not None:
        act_a = np.ascontiguousarray(xfr_active_t, dtype=np.uint8)
        if act_a.shape != (T, n_xfr):
            raise ValueError(f"xfr_active_t must have shape ({T}, {n_xfr}), got {act_a.shape}")
    out = np.zeros((T, M, 9), dtype=np.float64)
    rc = int(
        get_library().ng_ots_mp_recompute_admittance_c3(
            T, M,
            bl.ctypes.data if bl.size > 0 else 0,
            n_xfr,
            xf_arr.ctypes.data if n_xfr > 0 else 0,
            tau_a.ctypes.data if tau_a.size > 0 else 0,
            phi_a.ctypes.data if phi_a.size > 0 else 0,
            act_a.ctypes.data if (act_a is not None and act_a.size > 0) else 0,
            int(n_threads),
            out.ctypes.data if out.size > 0 else 0,
        )
    )
    if rc != 0:
        raise RuntimeError(f"ng_ots_mp_recompute_admittance_c3 failed: rc={rc}")
    return out


def project_c3_shunts_from_q_mismatch(
    bus_sol: np.ndarray,
    bus_q_mismatch: np.ndarray,
    shunts: C3ShuntSpecs | np.ndarray,
    shunt_steps_t: np.ndarray,
    *,
    q_mismatch_tol: float = 1e-6,
    n_threads: int = 0,
) -> dict[str, Any]:
    """Conflict-free parallel multi-period shunt jump projection from elastic bus Q mismatch."""
    bs = np.ascontiguousarray(bus_sol, dtype=np.float64)
    qm = np.ascontiguousarray(bus_q_mismatch, dtype=np.float64)
    if bs.ndim != 3 or bs.shape[2] != 6:
        raise ValueError(f"bus_sol must have shape (T, N, 6), got {bs.shape}")
    T, N = int(bs.shape[0]), int(bs.shape[1])
    if qm.shape != (T, N):
        raise ValueError(f"bus_q_mismatch must have shape ({T}, {N}), got {qm.shape}")
    sh_arr = (
        shunts.to_ffi_array()
        if isinstance(shunts, C3ShuntSpecs)
        else np.ascontiguousarray(shunts, dtype=C3_SHUNT_SPEC_DTYPE)
    )
    n_sh = int(sh_arr.size)
    steps_a = np.ascontiguousarray(shunt_steps_t, dtype=np.int32)
    if steps_a.shape != (T, n_sh):
        raise ValueError(f"shunt_steps_t must have shape ({T}, {n_sh}), got {steps_a.shape}")
    new_steps = np.zeros((T, n_sh), dtype=np.int32)
    per_period_moved = np.zeros(T, dtype=np.uintp)
    n_moved = ct.c_size_t(0)
    rc = int(
        get_library().ng_ots_mp_project_shunts_q_mismatch(
            T, N,
            bs.ctypes.data if bs.size > 0 else 0,
            qm.ctypes.data if qm.size > 0 else 0,
            n_sh,
            sh_arr.ctypes.data if n_sh > 0 else 0,
            steps_a.ctypes.data if steps_a.size > 0 else 0,
            float(q_mismatch_tol),
            int(n_threads),
            new_steps.ctypes.data if new_steps.size > 0 else 0,
            per_period_moved.ctypes.data if T > 0 else 0,
            ct.byref(n_moved),
        )
    )
    if rc != 0:
        raise RuntimeError(f"ng_ots_mp_project_shunts_q_mismatch failed: rc={rc}")
    return dict(
        new_shunt_steps=new_steps,
        n_moved=int(n_moved.value),
        per_period_moved=per_period_moved.astype(np.int64),
    )


def rank_multi_period_c3_moves(
    ends: np.ndarray,
    lines: np.ndarray,
    bus_sol: np.ndarray,
    thermal_sol: np.ndarray,
    cost_scales: float | np.ndarray | Sequence[float],
    *,
    shunts: C3ShuntSpecs | np.ndarray | None = None,
    shunt_steps_t: np.ndarray | None = None,
    transformers: C3TransformerSpecs | np.ndarray | None = None,
    xfr_tau_t: np.ndarray | None = None,
    xfr_phi_t: np.ndarray | None = None,
    xfr_active_t: np.ndarray | None = None,
    config: C3DiscreteControlConfig | None = None,
) -> np.ndarray:
    """Evaluate sparse-control sensitivities across `T` periods in parallel and rank Top-K C3 moves.

    Returns a structured NumPy array (`C3_MOVE_CANDIDATE_DTYPE`) sorted ascending by
    `predicted_delta_cost` (most negative = largest cost reduction).
    """
    ends_a = np.ascontiguousarray(ends, dtype=np.uintp)
    bs = np.ascontiguousarray(bus_sol, dtype=np.float64)
    th = np.ascontiguousarray(thermal_sol, dtype=np.float64)
    if bs.ndim != 3 or bs.shape[2] != 6:
        raise ValueError(f"bus_sol must have shape (T, N, 6), got {bs.shape}")
    T, N = int(bs.shape[0]), int(bs.shape[1])
    M = int(ends_a.shape[0])
    if th.shape != (T, M, 2):
        raise ValueError(f"thermal_sol must have shape ({T}, {M}, 2), got {th.shape}")
    ln = np.ascontiguousarray(lines, dtype=np.float64)
    if ln.shape == (M, 9):
        lines_pp = 0
    elif ln.shape == (T, M, 9):
        lines_pp = 1
    else:
        raise ValueError(f"lines must have shape ({M}, 9) or ({T}, {M}, 9), got {ln.shape}")
    cs = _normalize_cost_scales(cost_scales, T)
    n_sh, sh_arr, steps_a, n_xfr, xf_arr, tau_a, phi_a, act_a = _pack_shunts_and_xfrs(
        T, shunts, shunt_steps_t, transformers, xfr_tau_t, xfr_phi_t, xfr_active_t
    )
    cfg = config if config is not None else C3DiscreteControlConfig()
    cfg_c = cfg.to_ffi_struct()
    max_possible = T * (n_sh + 2 * n_xfr)
    if cfg.top_k_per_period > 0:
        max_possible = min(max_possible, T * cfg.top_k_per_period)
    if cfg.top_k_global > 0:
        max_possible = min(max_possible, cfg.top_k_global)

    out_buf = np.zeros(max_possible, dtype=C3_MOVE_CANDIDATE_DTYPE) if max_possible > 0 else None
    total_cnt = ct.c_size_t(0)
    rc = int(
        get_library().ng_ots_mp_rank_c3_moves(
            T, N, M,
            ends_a.ctypes.data if M > 0 else 0,
            ln.ctypes.data if ln.size > 0 else 0,
            lines_pp,
            bs.ctypes.data if bs.size > 0 else 0,
            th.ctypes.data if th.size > 0 else 0,
            cs.ctypes.data,
            int(cs.size),
            n_sh,
            sh_arr.ctypes.data if (sh_arr is not None and n_sh > 0) else 0,
            steps_a.ctypes.data if (steps_a is not None and steps_a.size > 0) else 0,
            n_xfr,
            xf_arr.ctypes.data if (xf_arr is not None and n_xfr > 0) else 0,
            tau_a.ctypes.data if (tau_a is not None and tau_a.size > 0) else 0,
            phi_a.ctypes.data if (phi_a is not None and phi_a.size > 0) else 0,
            act_a.ctypes.data if (act_a is not None and act_a.size > 0) else 0,
            ct.byref(cfg_c),
            max_possible,
            out_buf.ctypes.data if out_buf is not None else 0,
            ct.byref(total_cnt),
        )
    )
    if rc != 0:
        raise RuntimeError(f"ng_ots_mp_rank_c3_moves failed: rc={rc}")
    cnt = int(total_cnt.value)
    if out_buf is None or cnt == 0:
        return np.zeros(0, dtype=C3_MOVE_CANDIDATE_DTYPE)
    return out_buf[:cnt].copy()


def select_c3_greedy_batch_steps(
    ends: np.ndarray,
    lines: np.ndarray,
    bus_sol: np.ndarray,
    thermal_sol: np.ndarray,
    cost_scales: float | np.ndarray | Sequence[float],
    *,
    shunts: C3ShuntSpecs | np.ndarray | None = None,
    shunt_steps_t: np.ndarray | None = None,
    transformers: C3TransformerSpecs | np.ndarray | None = None,
    xfr_tau_t: np.ndarray | None = None,
    xfr_phi_t: np.ndarray | None = None,
    xfr_active_t: np.ndarray | None = None,
    config: C3DiscreteControlConfig | None = None,
) -> dict[str, Any]:
    """One-shot parallel sensitivity evaluation + Top-K ranking + conflict-aware greedy batch step selection."""
    ends_a = np.ascontiguousarray(ends, dtype=np.uintp)
    bs = np.ascontiguousarray(bus_sol, dtype=np.float64)
    th = np.ascontiguousarray(thermal_sol, dtype=np.float64)
    if bs.ndim != 3 or bs.shape[2] != 6:
        raise ValueError(f"bus_sol must have shape (T, N, 6), got {bs.shape}")
    T, N = int(bs.shape[0]), int(bs.shape[1])
    M = int(ends_a.shape[0])
    if th.shape != (T, M, 2):
        raise ValueError(f"thermal_sol must have shape ({T}, {M}, 2), got {th.shape}")
    ln = np.ascontiguousarray(lines, dtype=np.float64)
    if ln.shape == (M, 9):
        lines_pp = 0
    elif ln.shape == (T, M, 9):
        lines_pp = 1
    else:
        raise ValueError(f"lines must have shape ({M}, 9) or ({T}, {M}, 9), got {ln.shape}")
    cs = _normalize_cost_scales(cost_scales, T)
    n_sh, sh_arr, steps_a, n_xfr, xf_arr, tau_a, phi_a, act_a = _pack_shunts_and_xfrs(
        T, shunts, shunt_steps_t, transformers, xfr_tau_t, xfr_phi_t, xfr_active_t
    )
    cfg = config if config is not None else C3DiscreteControlConfig()
    cfg_c = cfg.to_ffi_struct()

    new_steps = np.zeros((T, n_sh), dtype=np.int32)
    new_tau = np.zeros((T, n_xfr), dtype=np.float64)
    new_phi = np.zeros((T, n_xfr), dtype=np.float64)
    per_period_pred = np.zeros(T, dtype=np.float64)
    summary = NgC3GreedySummary()

    max_moves = T * (n_sh + 2 * n_xfr)
    if cfg.top_k_per_period > 0:
        max_moves = min(max_moves, T * cfg.top_k_per_period)
    if cfg.top_k_global > 0:
        max_moves = min(max_moves, cfg.top_k_global)
    moves_buf = np.zeros(max_moves, dtype=C3_MOVE_CANDIDATE_DTYPE) if max_moves > 0 else None

    rc = int(
        get_library().ng_ots_mp_select_c3_greedy_steps(
            T, N, M,
            ends_a.ctypes.data if M > 0 else 0,
            ln.ctypes.data if ln.size > 0 else 0,
            lines_pp,
            bs.ctypes.data if bs.size > 0 else 0,
            th.ctypes.data if th.size > 0 else 0,
            cs.ctypes.data,
            int(cs.size),
            n_sh,
            sh_arr.ctypes.data if (sh_arr is not None and n_sh > 0) else 0,
            steps_a.ctypes.data if (steps_a is not None and steps_a.size > 0) else 0,
            n_xfr,
            xf_arr.ctypes.data if (xf_arr is not None and n_xfr > 0) else 0,
            tau_a.ctypes.data if (tau_a is not None and tau_a.size > 0) else 0,
            phi_a.ctypes.data if (phi_a is not None and phi_a.size > 0) else 0,
            act_a.ctypes.data if (act_a is not None and act_a.size > 0) else 0,
            ct.byref(cfg_c),
            new_steps.ctypes.data if new_steps.size > 0 else 0,
            new_tau.ctypes.data if new_tau.size > 0 else 0,
            new_phi.ctypes.data if new_phi.size > 0 else 0,
            per_period_pred.ctypes.data if T > 0 else 0,
            ct.byref(summary),
            max_moves,
            moves_buf.ctypes.data if moves_buf is not None else 0,
        )
    )
    if rc != 0:
        raise RuntimeError(f"ng_ots_mp_select_c3_greedy_steps failed: rc={rc}")
    n_app = int(summary.n_applied_moves)
    applied = (
        moves_buf[:n_app].copy()
        if (moves_buf is not None and n_app > 0)
        else np.zeros(0, dtype=C3_MOVE_CANDIDATE_DTYPE)
    )
    return dict(
        new_shunt_steps=new_steps,
        new_xfr_tau=new_tau,
        new_xfr_phi=new_phi,
        applied_moves=applied,
        total_predicted_delta_cost=float(summary.total_predicted_delta_cost),
        per_period_predicted_delta_cost=per_period_pred,
        n_shunt_moves=int(summary.n_shunt_moves),
        n_tap_moves=int(summary.n_tap_moves),
        n_phase_moves=int(summary.n_phase_moves),
    )
