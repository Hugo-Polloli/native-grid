# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Low-level ctypes bindings for `native_grid` C ABI (`native-grid-ffi`)."""

from __future__ import annotations

import ctypes as ct
import os
import sys
from functools import cache
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[2]

NG_EXPECTED_ABI_VERSION = 3

NG_FEAT_BUS_PQ_SOFT = 1 << 0
NG_FEAT_HVDC = 1 << 1
NG_FEAT_MP_EXTENDED = 1 << 2
NG_FEAT_DISCRETE_EX = 1 << 3
NG_FEAT_BATCH_OPF = 1 << 4
NG_FEAT_DC_LODF = 1 << 5
NG_FEAT_C3_MULTI_PERIOD_OTS = 1 << 6
NG_FEAT_AC_PI_REFINEMENT = 1 << 7
NG_FEAT_TERMINAL_LIMITS = 1 << 8
NG_FEAT_POWER_FLOW = 1 << 9
NG_FEAT_SELECTED_INV = 1 << 10


class NgBatchOpfSolveArgs(ct.Structure):
    _fields_ = [
        ("n_periods", ct.c_size_t),
        ("max_steps", ct.c_size_t),
        ("num_threads", ct.c_size_t),
        ("damping", ct.c_double),
        ("tol", ct.c_double),
        ("push", ct.c_double),
        ("loads", ct.c_void_p),
        ("buses", ct.c_void_p),
        ("bus_shunts", ct.c_void_p),
        ("lines", ct.c_void_p),
        ("gens", ct.c_void_p),
        ("hvdc_params", ct.c_void_p),
        ("soft_thermal", ct.c_void_p),
        ("soft_voltage", ct.c_void_p),
        ("soft_bus_pq", ct.c_void_p),
        ("soft_period_mask", ct.c_void_p),
        ("angle_limits", ct.c_void_p),
        ("init_bus", ct.c_void_p),
        ("init_gen", ct.c_void_p),
        ("init_thermal", ct.c_void_p),
        ("init_hvdc", ct.c_void_p),
        ("out_iters", ct.c_void_p),
        ("out_bus", ct.c_void_p),
        ("out_gen", ct.c_void_p),
        ("out_thermal", ct.c_void_p),
        ("out_angle_dual", ct.c_void_p),
        ("out_hvdc", ct.c_void_p),
        ("out_hvdc_aux", ct.c_void_p),
        ("out_thermal_slacks", ct.c_void_p),
        ("out_voltage_slacks", ct.c_void_p),
        ("out_bus_pq_slacks", ct.c_void_p),
        ("recovery", ct.c_uint8),
        ("auto_recovery", ct.c_uint8),
        ("soft_thermal_per_period", ct.c_uint8),
        ("soft_voltage_per_period", ct.c_uint8),
        ("soft_bus_pq_per_period", ct.c_uint8),
        ("angle_per_period", ct.c_uint8),
        ("_pad", ct.c_uint8 * 2),
        ("out_final_err", ct.c_void_p),
        ("deadline_s", ct.c_double),
    ]


class NgLodfViolation(ct.Structure):
    _fields_ = [
        ("period", ct.c_size_t),
        ("contingency_idx", ct.c_size_t),
        ("out_branch", ct.c_size_t),
        ("monitored_branch_idx", ct.c_size_t),
        ("lodf_val", ct.c_double),
        ("overload", ct.c_double),
        ("p_post", ct.c_double),
        ("s_post", ct.c_double),
        ("s_eff_ctg", ct.c_double),
    ]


class NgLodfScreenSummary(ct.Structure):
    _fields_ = [
        ("n_islanding", ct.c_size_t),
        ("n_violations", ct.c_size_t),
        ("global_max_overload", ct.c_double),
        ("total_worst_penalty", ct.c_double),
        ("total_avg_penalty", ct.c_double),
        ("total_c3_penalty", ct.c_double),
    ]


class NgLodfScreenArgs(ct.Structure):
    _fields_ = [
        ("contingencies", ct.c_void_p),
        ("n_contingencies", ct.c_size_t),
        ("n_periods", ct.c_size_t),
        ("f_base", ct.c_void_p),
        ("q_base", ct.c_void_p),
        ("s_max_ctg", ct.c_void_p),
        ("c_s", ct.c_double),
        ("dt", ct.c_void_p),
        ("top_m", ct.c_size_t),
        ("cut_tol", ct.c_double),
        ("min_cut_lodf", ct.c_double),
        ("num_threads", ct.c_size_t),
        ("out_ctg_status", ct.c_void_p),
        ("out_max_overload", ct.c_void_p),
        ("out_sum_overload", ct.c_void_p),
        ("out_penalty_cost", ct.c_void_p),
        ("out_period_worst_penalty", ct.c_void_p),
        ("out_period_avg_penalty", ct.c_void_p),
        ("out_violations", ct.c_void_p),
        ("out_summary", ct.c_void_p),
    ]


class NgC3ShuntSpec(ct.Structure):
    _fields_ = [
        ("bus", ct.c_size_t),
        ("gs_step", ct.c_double),
        ("bs_step", ct.c_double),
        ("step_lb", ct.c_int32),
        ("step_ub", ct.c_int32),
    ]


class NgC3TransformerSpec(ct.Structure):
    _fields_ = [
        ("branch", ct.c_size_t),
        ("g_sr", ct.c_double),
        ("b_sr", ct.c_double),
        ("b_ch", ct.c_double),
        ("g_fr", ct.c_double),
        ("b_fr", ct.c_double),
        ("g_to", ct.c_double),
        ("b_to", ct.c_double),
        ("rate_sq", ct.c_double),
        ("tau_min", ct.c_double),
        ("tau_max", ct.c_double),
        ("tau_step", ct.c_double),
        ("phi_min", ct.c_double),
        ("phi_max", ct.c_double),
        ("phi_step", ct.c_double),
    ]


class NgC3MoveCandidate(ct.Structure):
    _fields_ = [
        ("period", ct.c_size_t),
        ("device_idx", ct.c_size_t),
        ("element_idx", ct.c_size_t),
        ("current_value", ct.c_double),
        ("target_value", ct.c_double),
        ("delta", ct.c_double),
        ("sensitivity", ct.c_double),
        ("predicted_delta_cost", ct.c_double),
        ("kind", ct.c_uint8),
        ("_pad", ct.c_uint8 * 7),
    ]


class NgC3DiscreteConfig(ct.Structure):
    _fields_ = [
        ("min_predicted_gain", ct.c_double),
        ("cont_tap_step", ct.c_double),
        ("cont_phi_step", ct.c_double),
        ("max_bus_delta_bs", ct.c_double),
        ("top_k_global", ct.c_size_t),
        ("top_k_per_period", ct.c_size_t),
        ("max_shunts_per_bus", ct.c_size_t),
        ("n_threads", ct.c_size_t),
        ("max_shunt_step_delta", ct.c_int32),
        ("max_tap_lattice_steps", ct.c_uint32),
        ("max_phi_lattice_steps", ct.c_uint32),
        ("gradient_scaled_continuous_steps", ct.c_uint8),
        ("enable_shunts", ct.c_uint8),
        ("enable_taps", ct.c_uint8),
        ("enable_phases", ct.c_uint8),
    ]


class NgC3GreedySummary(ct.Structure):
    _fields_ = [
        ("total_predicted_delta_cost", ct.c_double),
        ("n_applied_moves", ct.c_size_t),
        ("n_shunt_moves", ct.c_size_t),
        ("n_tap_moves", ct.c_size_t),
        ("n_phase_moves", ct.c_size_t),
    ]


LODF_VIOLATION_DTYPE = np.dtype(
    [
        ("period", np.uintp),
        ("contingency_idx", np.uintp),
        ("out_branch", np.uintp),
        ("monitored_branch_idx", np.uintp),
        ("lodf_val", np.float64),
        ("overload", np.float64),
        ("p_post", np.float64),
        ("s_post", np.float64),
        ("s_eff_ctg", np.float64),
    ],
    align=True,
)

C3_SHUNT_SPEC_DTYPE = np.dtype(
    [
        ("bus", np.uintp),
        ("gs_step", np.float64),
        ("bs_step", np.float64),
        ("step_lb", np.int32),
        ("step_ub", np.int32),
    ],
    align=True,
)

C3_XFR_SPEC_DTYPE = np.dtype(
    [
        ("branch", np.uintp),
        ("g_sr", np.float64),
        ("b_sr", np.float64),
        ("b_ch", np.float64),
        ("g_fr", np.float64),
        ("b_fr", np.float64),
        ("g_to", np.float64),
        ("b_to", np.float64),
        ("rate_sq", np.float64),
        ("tau_min", np.float64),
        ("tau_max", np.float64),
        ("tau_step", np.float64),
        ("phi_min", np.float64),
        ("phi_max", np.float64),
        ("phi_step", np.float64),
    ],
    align=True,
)

C3_MOVE_CANDIDATE_DTYPE = np.dtype(
    [
        ("period", np.uintp),
        ("device_idx", np.uintp),
        ("element_idx", np.uintp),
        ("current_value", np.float64),
        ("target_value", np.float64),
        ("delta", np.float64),
        ("sensitivity", np.float64),
        ("predicted_delta_cost", np.float64),
        ("kind", np.uint8),
        ("_pad", np.uint8, (7,)),
    ],
    align=True,
)


def _default_lib_name() -> str:
    if sys.platform == "win32":
        return "native_grid.dll"
    if sys.platform == "darwin":
        return "libnative_grid.dylib"
    return "libnative_grid.so"


def find_library_path() -> Path:
    env_override = os.environ.get("NATIVE_GRID_LIB")
    if env_override:
        p = Path(env_override)
        if not p.is_file():
            raise FileNotFoundError(f"NATIVE_GRID_LIB does not name a file: {p}")
        return p.resolve()
    name = _default_lib_name()
    candidates = [
        Path(__file__).resolve().parent / name,
        PKG_ROOT / "target" / "release" / name,
        PKG_ROOT / "target" / "debug" / name,
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"Could not find {name}. Run `cargo build --release -p native-grid-ffi` in {PKG_ROOT}."
    )


@cache
def get_library() -> ct.CDLL:
    """Load `native_grid` shared library and bind all C ABI signatures."""
    lib_path = find_library_path()
    lib = ct.CDLL(str(lib_path))

    ptr = ct.c_void_p
    size = ct.c_size_t
    f64 = ct.c_double
    u8 = ct.c_uint8
    u32 = ct.c_uint32
    u64 = ct.c_uint64
    i32 = ct.c_int32

    u2 = np.ctypeslib.ndpointer(dtype=np.uintp, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    u1 = np.ctypeslib.ndpointer(dtype=np.uintp, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    u1_w = np.ctypeslib.ndpointer(dtype=np.uintp, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    u8_1_w = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    f2 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    f2_w = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    f1 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    f1_w = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    f_any = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    f_any_w = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))

    # 0. Metadata, connectivity, bridges, ordering
    lib.ng_abi_version.argtypes = []
    lib.ng_abi_version.restype = u32

    abi_ver = int(lib.ng_abi_version())
    if abi_ver != NG_EXPECTED_ABI_VERSION:
        raise RuntimeError(
            f"native_grid ABI version mismatch: library reports v{abi_ver}, "
            f"Python bindings require v{NG_EXPECTED_ABI_VERSION} ({lib_path}). "
            f"Rebuild with `cargo build --release -p native-grid-ffi`."
        )

    lib.ng_abi_features.argtypes = []
    lib.ng_abi_features.restype = u64

    if lib.ng_abi_features() & NG_FEAT_POWER_FLOW:
        lib.ng_pf_create.argtypes = [size, size, ptr, u2, f2]
        lib.ng_pf_create.restype = ptr
        lib.ng_pf_destroy.argtypes = [ptr]
        lib.ng_pf_destroy.restype = None
        lib.ng_pf_solve.argtypes = [
            ptr, f2, ptr, size, ptr, f64, u32, u8, size, ptr, ptr, ptr, ptr,
        ]
        lib.ng_pf_solve.restype = i32
        if hasattr(lib, "ng_pf_solve_exact"):
            lib.ng_pf_solve_exact.argtypes = lib.ng_pf_solve.argtypes
            lib.ng_pf_solve_exact.restype = i32
        lib.ng_pf_impedance.argtypes = [ptr, size, u1, ptr, size, f1, size, u1, size, ptr, ptr, ptr]
        lib.ng_pf_impedance.restype = i32
        lib.ng_pf_fault.argtypes = [ptr, size, u1, ptr, ptr, size, f64, f64, ptr, ptr, ptr]
        lib.ng_pf_fault.restype = i32
        if hasattr(lib, "ng_pf_driving_point"):
            lib.ng_pf_driving_point.argtypes = [ptr, size, u1, ptr, f64, size, ptr, ptr]
            lib.ng_pf_driving_point.restype = i32
        if hasattr(lib, "ng_pf_all_bus_faults"):
            lib.ng_pf_all_bus_faults.argtypes = [ptr, size, u1, ptr, ptr, f64, f64, ptr, ptr]
            lib.ng_pf_all_bus_faults.restype = i32

    lib.ng_connected_components.argtypes = [size, size, u2]
    lib.ng_connected_components.restype = size

    lib.ng_find_bridges.argtypes = [size, size, u2, ptr, u8_1_w]
    lib.ng_find_bridges.restype = i32

    lib.ng_order.argtypes = [size, size, u2, u1_w]
    lib.ng_order.restype = None

    # 1. Single-period AC-OPF + 2-tier elastic TCRP
    lib.ng_opf_create.argtypes = [size, size, size, u2, f2, f2, f2]
    lib.ng_opf_create.restype = ptr

    lib.ng_opf_destroy.argtypes = [ptr]
    lib.ng_opf_destroy.restype = None

    lib.ng_opf_set_thermal_soft.argtypes = [ptr, ptr]
    lib.ng_opf_set_thermal_soft.restype = i32

    lib.ng_opf_set_voltage_soft.argtypes = [ptr, ptr]
    lib.ng_opf_set_voltage_soft.restype = i32

    lib.ng_opf_get_thermal_slacks.argtypes = [ptr, f2_w]
    lib.ng_opf_get_thermal_slacks.restype = i32

    lib.ng_opf_get_voltage_slacks.argtypes = [ptr, f2_w]
    lib.ng_opf_get_voltage_slacks.restype = i32

    lib.ng_opf_set_bus_pq_soft.argtypes = [ptr, ptr]
    lib.ng_opf_set_bus_pq_soft.restype = i32

    lib.ng_opf_get_bus_pq_slacks.argtypes = [ptr, f2_w]
    lib.ng_opf_get_bus_pq_slacks.restype = i32

    lib.ng_opf_set_hvdc.argtypes = [ptr, size, ptr, ptr]
    lib.ng_opf_set_hvdc.restype = i32

    lib.ng_opf_get_hvdc_aux.argtypes = [ptr, f2_w]
    lib.ng_opf_get_hvdc_aux.restype = i32

    lib.ng_opf_transformer_start.argtypes = [ptr, f1, f1, size, f1_w, f1_w]
    lib.ng_opf_transformer_start.restype = i32

    lib.ng_opf_transformer_start_standalone.argtypes = [
        size, size, u2, f1, f1, f1, size, f1_w, f1_w,
    ]
    lib.ng_opf_transformer_start_standalone.restype = i32

    lib.ng_opf_solve.argtypes = [
        ptr, f2, f2_w, f2_w, f2_w, size, f64, f64, f64, f1_w, ptr, u8,
    ]
    lib.ng_opf_solve.restype = i32

    lib.ng_opf_solve_ext.argtypes = [
        ptr, f2, f2_w, f2_w, f2_w, size, f64, f64, f64, f1_w, ptr, u8, ptr,
    ]
    lib.ng_opf_solve_ext.restype = i32

    if lib.ng_abi_features() & NG_FEAT_AC_PI_REFINEMENT:
        if not hasattr(lib, "ng_opf_polish_hard") or not hasattr(lib, "ng_opf_audit_pi"):
            raise RuntimeError("rebuild native-grid with both AC pi refinement entry points")
        lib.ng_opf_polish_hard.argtypes = [
            size,
            size,
            size,
            u2,
            f2,
            f2,
            f2,
            f2,
            f2,
            f2_w,
            f2_w,
            f2,
            f1,
            f64,
        ]
        lib.ng_opf_polish_hard.restype = i32
        lib.ng_opf_audit_pi.argtypes = [
            size,
            size,
            size,
            u2,
            f2,
            f2,
            f2,
            f2,
            f64,
            f2,
            f2,
            f2,
            f2,
            f1,
            f64,
            f1_w,
        ]
        lib.ng_opf_audit_pi.restype = i32

    if lib.ng_abi_features() & NG_FEAT_TERMINAL_LIMITS:
        if not hasattr(lib, "ng_opfs_set_terminal_limits") or not hasattr(lib, "ng_opf_audit_terminals"):
            raise RuntimeError("native-grid is missing the advertised terminal limit API")
        lib.ng_opfs_set_terminal_limits.argtypes = [ptr, size, ptr]
        lib.ng_opfs_set_terminal_limits.restype = i32
        lib.ng_opf_audit_terminals.argtypes = [
            size, size, size, u2, f2, f2, f2, f2, f2, f64, f2, f2, f2, f2, f1, f64, f1_w
        ]
        lib.ng_opf_audit_terminals.restype = i32

    lib.ng_opf_audit.argtypes = [
        size, size, size,
        u2, f2, f2, f2, f2, f64,
        f2, f2, f2, f2, f1,
        ptr, ptr, ptr, ptr,
        f64, f1_w,
    ]
    lib.ng_opf_audit.restype = i32

    lib.ng_opf_audit_ex.argtypes = [
        size, size, size, size,
        u2, f2, f2, f2, f2, f64,
        f2, f2, f2, f2, f1,
        ptr, ptr, ptr, ptr,
        ptr, ptr, ptr, ptr, ptr, ptr,
        f64, f1_w,
    ]
    lib.ng_opf_audit_ex.restype = i32

    # 1B. In-place updatable OpfSolver handle (zero SymbolicPlan rebuild)
    lib.ng_opfs_create.argtypes = [size, size, size, size, u2, f2, f2, f2, ptr, ptr]
    lib.ng_opfs_create.restype = ptr

    lib.ng_opfs_destroy.argtypes = [ptr]
    lib.ng_opfs_destroy.restype = None

    lib.ng_opfs_plan_id.argtypes = [ptr]
    lib.ng_opfs_plan_id.restype = size

    lib.ng_opfs_update_buses.argtypes = [ptr, f2]
    lib.ng_opfs_update_buses.restype = i32

    lib.ng_opfs_update_bus_shunts.argtypes = [ptr, f2]
    lib.ng_opfs_update_bus_shunts.restype = i32

    lib.ng_opfs_update_lines.argtypes = [ptr, f2]
    lib.ng_opfs_update_lines.restype = i32

    lib.ng_opfs_update_gens.argtypes = [ptr, f2]
    lib.ng_opfs_update_gens.restype = i32

    lib.ng_opfs_set_internal_threads.argtypes = [ptr, size]
    lib.ng_opfs_set_internal_threads.restype = i32

    lib.ng_opfs_set_soft_tcrp.argtypes = [ptr, ptr, ptr, ptr]
    lib.ng_opfs_set_soft_tcrp.restype = i32

    lib.ng_opfs_set_hvdc.argtypes = [ptr, size, ptr, ptr]
    lib.ng_opfs_set_hvdc.restype = i32

    lib.ng_opfs_solve.argtypes = [
        ptr, f2, f2_w, f2_w, f2_w, ptr, ptr, size, f64, f64, f64, u8,
    ]
    lib.ng_opfs_solve.restype = i32

    lib.ng_opfs_get_thermal_slacks.argtypes = [ptr, f2_w]
    lib.ng_opfs_get_thermal_slacks.restype = i32

    lib.ng_opfs_get_voltage_slacks.argtypes = [ptr, f2_w]
    lib.ng_opfs_get_voltage_slacks.restype = i32

    lib.ng_opfs_get_bus_pq_slacks.argtypes = [ptr, f2_w]
    lib.ng_opfs_get_bus_pq_slacks.restype = i32

    lib.ng_opfs_get_hvdc_aux.argtypes = [ptr, f2_w]
    lib.ng_opfs_get_hvdc_aux.restype = i32

    # 1C. Parallel multi-period BatchOpfSolver (`native-grid-core::batch`)
    lib.ng_batch_opf_create.argtypes = [size, size, size, size, u2, f2, f2, f2, ptr, ptr]
    lib.ng_batch_opf_create.restype = ptr

    lib.ng_batch_opf_destroy.argtypes = [ptr]
    lib.ng_batch_opf_destroy.restype = None

    lib.ng_batch_opf_plan_id.argtypes = [ptr]
    lib.ng_batch_opf_plan_id.restype = size

    lib.ng_batch_opf_solve.argtypes = [ptr, ct.POINTER(NgBatchOpfSolveArgs)]
    lib.ng_batch_opf_solve.restype = i32

    # 2. Zero-rebuild Batched SIMD N-1
    lib.ng_batch_create.argtypes = [
        size, size, size,
        u2, f2, f2, f2, f2, f1, f1,
        size, u8,
    ]
    lib.ng_batch_create.restype = ptr

    lib.ng_batch_destroy.argtypes = [ptr]
    lib.ng_batch_destroy.restype = None

    lib.ng_batch_stats.argtypes = [
        ptr, ct.POINTER(size), ct.POINTER(size), ct.POINTER(size), ct.POINTER(size),
    ]
    lib.ng_batch_stats.restype = None

    lib.ng_batch_exec_create.argtypes = [ptr, size, u8, u8]
    lib.ng_batch_exec_create.restype = ptr

    lib.ng_batch_exec_destroy.argtypes = [ptr]
    lib.ng_batch_exec_destroy.restype = None

    lib.ng_batch_solve_base.argtypes = [
        ptr, ptr, f2,
        ptr, ptr, ptr, ptr,
        ct.POINTER(i32), ct.POINTER(f64),
    ]
    lib.ng_batch_solve_base.restype = i32

    lib.ng_batch_solve_n1.argtypes = [
        ptr, ptr, f2,
        ptr, ptr, ptr, ptr,
        u1, size, size, u32,
        ptr, ptr, ptr, ptr,
        ptr, ptr, ptr, ptr,
    ]
    lib.ng_batch_solve_n1.restype = i32

    # 2B. Parallel Sparse DC-LODF Contingency Screener (`native-grid-scopf::lodf`)
    lib.ng_lodf_create.argtypes = [size, size, ptr, ptr, ptr, u8, size, u8, f64]
    lib.ng_lodf_create.restype = ptr

    lib.ng_lodf_destroy.argtypes = [ptr]
    lib.ng_lodf_destroy.restype = None

    lib.ng_lodf_stats.argtypes = [ptr, u1_w]
    lib.ng_lodf_stats.restype = i32

    lib.ng_lodf_is_bridge_all.argtypes = [ptr, ptr]
    lib.ng_lodf_is_bridge_all.restype = i32
    if hasattr(lib, "ng_lodf_leverage"):
        lib.ng_lodf_leverage.argtypes = [ptr, size, u8, ptr, ptr, ptr, ptr]
        lib.ng_lodf_leverage.restype = i32

    lib.ng_lodf_solve_dc_flows.argtypes = [ptr, f1, ptr, f1_w, ptr]
    lib.ng_lodf_solve_dc_flows.restype = i32

    lib.ng_lodf_ptdf_transfer.argtypes = [ptr, size, size, ptr]
    lib.ng_lodf_ptdf_transfer.restype = i32

    lib.ng_lodf_column.argtypes = [
        ptr, size, ct.POINTER(u8), ct.POINTER(f64), ct.POINTER(f64), ptr,
    ]
    lib.ng_lodf_column.restype = i32

    lib.ng_lodf_screen_multi_period.argtypes = [ptr, ct.POINTER(NgLodfScreenArgs)]
    lib.ng_lodf_screen_multi_period.restype = i32

    lib.ng_lodf_build_sparse.argtypes = [ptr, ptr, size, f64, size]
    lib.ng_lodf_build_sparse.restype = ptr

    lib.ng_sparse_lodf_destroy.argtypes = [ptr]
    lib.ng_sparse_lodf_destroy.restype = None

    lib.ng_sparse_lodf_stats.argtypes = [ptr, u1_w]
    lib.ng_sparse_lodf_stats.restype = i32

    lib.ng_sparse_lodf_screen_multi_period.argtypes = [ptr, ct.POINTER(NgLodfScreenArgs)]
    lib.ng_sparse_lodf_screen_multi_period.restype = i32

    # 3. Coupled Block-Arrowhead Schur AC-SCOPF
    lib.ng_arrowhead_create.argtypes = [
        size, size, size, size,
        u2, f2, f2, f2, f2, f2,
        ptr, f64, size, ptr, ptr, size,
    ]
    lib.ng_arrowhead_create.restype = ptr

    lib.ng_arrowhead_destroy.argtypes = [ptr]
    lib.ng_arrowhead_destroy.restype = None

    lib.ng_arrowhead_solve.argtypes = [
        ptr, size, f64,
        f_any_w, f_any_w, f_any_w, f_any_w, ptr, f1_w,
    ]
    lib.ng_arrowhead_solve.restype = i32

    # 4. Multi-period MP-BlockTridiag
    lib.ng_mp_order.argtypes = [size, size, u2, u1_w]
    lib.ng_mp_order.restype = None

    lib.ng_mp_create.argtypes = [
        size, f64, size, size, size, size,
        u2, f2, f2, f2, ptr,
    ]
    lib.ng_mp_create.restype = ptr

    lib.ng_mp_destroy.argtypes = [ptr]
    lib.ng_mp_destroy.restype = None

    lib.ng_mp_transformer_start.argtypes = [ptr, f1, f1, size, f1_w, f1_w]
    lib.ng_mp_transformer_start.restype = i32

    lib.ng_mp_solve_anchor.argtypes = [
        ptr, size, f2, f2_w, f2_w, f2_w, f2_w, f64, size,
    ]
    lib.ng_mp_solve_anchor.restype = i32

    lib.ng_mp_warmstart_decoupled.argtypes = [
        ptr, f2, f2_w, f2_w, f2_w, f2_w, f64, size,
    ]
    lib.ng_mp_warmstart_decoupled.restype = i32

    lib.ng_mp_solve.argtypes = [
        ptr, f2, f2_w, f2_w, f2_w, f2_w, ptr, ptr,
        size, f64, f64, f64, f1_w, u8,
    ]
    lib.ng_mp_solve.restype = i32

    lib.ng_mp_set_deadline_s.argtypes = [ptr, f64]
    lib.ng_mp_set_deadline_s.restype = i32

    lib.ng_mp_num_ramps.argtypes = [ptr]
    lib.ng_mp_num_ramps.restype = size

    lib.ng_mp_set_dt_periods.argtypes = [ptr, ptr]
    lib.ng_mp_set_dt_periods.restype = i32

    lib.ng_mp_set_gen_period_bounds.argtypes = [ptr, ptr]
    lib.ng_mp_set_gen_period_bounds.restype = i32

    lib.ng_mp_set_ramp_asymmetric.argtypes = [ptr, ptr]
    lib.ng_mp_set_ramp_asymmetric.restype = i32

    lib.ng_mp_set_bus_period_shunts.argtypes = [ptr, ptr]
    lib.ng_mp_set_bus_period_shunts.restype = i32

    lib.ng_mp_set_lines_period.argtypes = [ptr, ptr]
    lib.ng_mp_set_lines_period.restype = i32

    lib.ng_mp_set_bus_pq_soft.argtypes = [ptr, ptr]
    lib.ng_mp_set_bus_pq_soft.restype = i32

    lib.ng_mp_get_bus_pq_slacks.argtypes = [ptr, f2_w]
    lib.ng_mp_get_bus_pq_slacks.restype = i32

    lib.ng_mp_set_thermal_soft.argtypes = [ptr, ptr]
    lib.ng_mp_set_thermal_soft.restype = i32

    lib.ng_mp_get_thermal_slacks.argtypes = [ptr, f2_w]
    lib.ng_mp_get_thermal_slacks.restype = i32

    lib.ng_mp_set_hvdc.argtypes = [ptr, size, ptr, ptr]
    lib.ng_mp_set_hvdc.restype = i32

    lib.ng_mp_set_hvdc_state.argtypes = [ptr, ptr]
    lib.ng_mp_set_hvdc_state.restype = i32

    lib.ng_mp_get_hvdc_state.argtypes = [ptr, f2_w]
    lib.ng_mp_get_hvdc_state.restype = i32

    lib.ng_mp_set_energy_windows.argtypes = [ptr, size, ptr, ptr]
    lib.ng_mp_set_energy_windows.restype = i32

    lib.ng_mp_get_energy_window_state.argtypes = [ptr, f2_w]
    lib.ng_mp_get_energy_window_state.restype = i32

    # 5. AC-OTS Dual Sensitivity, SC-OTS Topology & Discrete Controls
    lib.ng_ots_first_order_sensitivity.argtypes = [
        size, size, u2, f2, f2, f2, f1, f64, f2_w,
    ]
    lib.ng_ots_first_order_sensitivity.restype = i32

    if hasattr(lib, "ng_ots_second_order"):
        lib.ng_ots_second_order.argtypes = [
            size, size, size, u2, f2, f2, f2, f2, f64, f2, f2, f2, f2, f1, f2_w, f2_w, f1_w,
        ]
        lib.ng_ots_second_order.restype = i32
        if hasattr(lib, "ng_ots_second_order_with_rating"):
            lib.ng_ots_second_order_with_rating.argtypes = [*lib.ng_ots_second_order.argtypes, f1_w]
            lib.ng_ots_second_order_with_rating.restype = i32

    lib.ng_ots_check_scots_topology.argtypes = [
        size, size, u2, ptr, size, u1_w,
    ]
    lib.ng_ots_check_scots_topology.restype = i32

    lib.ng_discrete_sensitivities.argtypes = [
        size, size, u2, f2, f1, f2, f2, f64, f1_w, f1_w, f1_w,
    ]
    lib.ng_discrete_sensitivities.restype = i32

    lib.ng_discrete_sensitivities_ex.argtypes = [
        size, size, u2, f2, f1, f2, f2, f64, ptr, ptr, ptr, ptr,
    ]
    lib.ng_discrete_sensitivities_ex.restype = i32

    lib.ng_discrete_recompute_admittance.argtypes = [
        size, f1, f1, f1, f1, f1, f1, f2_w,
    ]
    lib.ng_discrete_recompute_admittance.restype = i32

    lib.ng_discrete_recompute_admittance_c3.argtypes = [
        size, f1, f1, f1, f1, f1, f1, f1, f1, f1, f1, f2_w,
    ]
    lib.ng_discrete_recompute_admittance_c3.restype = i32

    # 5B. Multi-period C3 discrete control sensitivity & move selection (`native-grid-ots::c3_multi_period`)
    lib.ng_ots_mp_sensitivities.argtypes = [
        size, size, size, ptr, ptr, u8, ptr, u8, ptr, ptr, ptr, size, size,
        ptr, ptr, ptr, ptr,
    ]
    lib.ng_ots_mp_sensitivities.restype = i32

    lib.ng_ots_mp_assemble_bus_shunts.argtypes = [
        size, size, ptr, size, ptr, ptr, size, ptr,
    ]
    lib.ng_ots_mp_assemble_bus_shunts.restype = i32

    lib.ng_ots_mp_recompute_admittance_c3.argtypes = [
        size, size, ptr, size, ptr, ptr, ptr, ptr, size, ptr,
    ]
    lib.ng_ots_mp_recompute_admittance_c3.restype = i32

    lib.ng_ots_mp_project_shunts_q_mismatch.argtypes = [
        size, size, ptr, ptr, size, ptr, ptr, f64, size, ptr, ptr, ptr,
    ]
    lib.ng_ots_mp_project_shunts_q_mismatch.restype = i32

    lib.ng_ots_mp_rank_c3_moves.argtypes = [
        size, size, size, ptr, ptr, u8, ptr, ptr, ptr, size,
        size, ptr, ptr, size, ptr, ptr, ptr, ptr,
        ct.POINTER(NgC3DiscreteConfig), size, ptr, ct.POINTER(size),
    ]
    lib.ng_ots_mp_rank_c3_moves.restype = i32

    lib.ng_ots_mp_select_c3_greedy_steps.argtypes = [
        size, size, size, ptr, ptr, u8, ptr, ptr, ptr, size,
        size, ptr, ptr, size, ptr, ptr, ptr, ptr,
        ct.POINTER(NgC3DiscreteConfig),
        ptr, ptr, ptr, ptr, ct.POINTER(NgC3GreedySummary), size, ptr,
    ]
    lib.ng_ots_mp_select_c3_greedy_steps.restype = i32

    _ = f_any
    return lib
