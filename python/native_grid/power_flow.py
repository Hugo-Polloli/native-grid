"""AC power flow, balanced faults and harmonic impedance on a MATPOWER network."""
from __future__ import annotations

from dataclasses import dataclass
import weakref

import numpy as np

from .api import OpfPoint
from .ffi import NG_FEAT_POWER_FLOW, get_library
from .matpower import MatpowerCase


@dataclass(frozen=True)
class PowerFlowResult:
    status: str
    iterations: int
    mismatch: float
    voltage: np.ndarray
    injection: np.ndarray
    limited: np.ndarray
    kinds: np.ndarray
    q_spec: np.ndarray

    @property
    def ok(self):
        return self.status == "converged"


@dataclass(frozen=True)
class PowerFlowScreen:
    """Outage rows in input order. Voltage and limit arrays have one column per bus."""

    status: np.ndarray
    iterations: np.ndarray
    mismatch: np.ndarray
    voltage: np.ndarray
    limited: np.ndarray

    @property
    def ok(self) -> np.ndarray:
        return self.status == "converged"


@dataclass(frozen=True)
class FaultResult:
    impedance: complex
    current: complex
    voltage: np.ndarray
    backward_error: float


@dataclass(frozen=True)
class AllBusFaultResult:
    """All-bus balanced fault driving-point impedances Z_ii and fault currents I_fault,i."""

    impedance: np.ndarray
    current: np.ndarray


_STATUS = {-3: "linear failure", -2: "internal error", -1: "invalid input", 0: "converged",
           1: "island", 2: "no convergence", 3: "reactive limits", 4: "nonfinite result"}
_REPORT = np.dtype([("code", "i4"), ("steps", "u4"), ("mismatch", "f8")], align=True)


def _check(code):
    if code == -1:
        raise ValueError("invalid power flow inputs")
    if code:
        raise RuntimeError(_STATUS.get(code, f"power flow failed ({code})"))


def _indices(data, upper):
    a = np.asarray(data)
    if a.ndim != 1 or a.size == 0 or a.dtype.kind not in "iu" or np.any(a < 0) or np.any(a >= upper):
        raise ValueError("expected nonempty in-range indices")
    return np.ascontiguousarray(a, dtype=np.uintp)


def _complex(data, size):
    a = np.ascontiguousarray(data, dtype=np.complex128)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f"expected {size} finite complex values")
    return a


@dataclass(frozen=True)
class _Network:
    """Share the handle lifetime when a schedule is copied."""

    ptr: int
    buses: int
    branches: int


class PowerFlow:
    """Reusable positive-sequence network in internal bus and branch order.

    With no dispatch the case supplies P, Q, bus types and generator Vg.
    An OPF dispatch supplies generation and voltage controls at online
    generator buses. Its angles and PQ magnitudes never initialize Newton.
    A generator-free reference moves to the largest aggregate online Pmax.
    All schedules, impedances and results use per unit on the case base.
    """

    def __init__(self, case: MatpowerCase, *, dispatch: OpfPoint | None = None):
        lib = get_library()
        if not lib.ng_abi_features() & NG_FEAT_POWER_FLOW:
            raise RuntimeError("power flow requires native-grid built with the native-lu feature")
        g = case.grid
        n = g.nb
        m = g.ne
        b, units = case.bus[case.bus_rows], case.gen[case.gen_rows]
        positions = {int(row[0]): i for i, row in enumerate(b)}
        gb = np.array([positions[int(i)] for i in units[:, 0]], dtype=np.int64)
        online = np.bincount(gb, minlength=n) > 0
        if not online.any():
            raise ValueError("power flow needs an online generator")
        self.slack = int(g.slack_idx[0])
        if not online[self.slack]:
            cap = np.bincount(gb, weights=units[:, 8], minlength=n)
            self.slack = int(np.argmax(np.where(online, cap, -np.inf)))
        self.p_spec, self.q_spec = -b[:, 2] / g.base_mva, -b[:, 3] / g.base_mva
        if dispatch is None:
            self.kinds = np.where((b[:, 1] == 2) & online, 2, 1)
            self.vm_set = b[:, 7].copy()
            np.add.at(self.p_spec, gb, units[:, 1] / g.base_mva)
            np.add.at(self.q_spec, gb, units[:, 2] / g.base_mva)
            for i, vg in zip(gb, units[:, 5]):
                if vg > 0.0:
                    self.vm_set[i] = vg
        else:
            x = np.asarray(dispatch.x)
            if x.shape != (2 * (n + g.ng),) or np.iscomplexobj(x) or not np.isfinite(x).all():
                raise ValueError("invalid OPF dispatch")
            vm, _, pg, qg = np.split(x, [n, 2*n, 2*n + g.ng])
            self.vm_set = np.where(online, vm, 1.)
            self.kinds = np.where(online, 2, 1)
            np.add.at(self.p_spec, g.gen_bus_idx, pg)
            np.add.at(self.q_spec, g.gen_bus_idx, qg)
        self.kinds[self.slack] = 3
        self.q_min = (np.bincount(gb, weights=units[:, 4], minlength=n) - b[:, 3]) / g.base_mva
        self.q_max = (np.bincount(gb, weights=units[:, 3], minlength=n) - b[:, 3]) / g.base_mva
        ends = np.ascontiguousarray(np.column_stack((g.f_idx, g.t_idx)), dtype=np.uintp)
        shunt = _complex(g.gs_pu + 1j*g.bs_pu, n)
        lines = np.ascontiguousarray(np.column_stack((
            g.r_pu, g.x_pu, g.b_pu, g.tap_ratio, g.shift_rad,
        )), dtype=np.float64)
        if ends.shape != (m, 2) or lines.shape != (m, 5):
            raise ValueError("invalid network shape")
        ptr = lib.ng_pf_create(n, m, shunt.ctypes.data, ends, lines)
        if not ptr:
            raise ValueError("invalid or disconnected power flow network")
        self._lib = lib
        self._network = _Network(ptr, n, m)
        weakref.finalize(self._network, lib.ng_pf_destroy, ptr)

    @property
    def n(self):
        return self._network.buses

    @property
    def m(self):
        return self._network.branches

    def _run(self, cuts, initial, tol, max_steps, reactive_limits, threads, *,
             voltages_only=False, exact=False):
        if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)) or not 1 <= max_steps <= 2**32-1:
            raise ValueError("invalid iteration cap")
        if isinstance(threads, bool) or not isinstance(threads, (int, np.integer)) or not 1 <= threads <= 2**31-1:
            raise ValueError("invalid thread count")
        if not np.isfinite(tol) or tol <= 0.0:
            raise ValueError("expected a positive tolerance")
        v0 = None if initial is None else _complex(initial, self.n)
        count = 1 if cuts is None else len(cuts)
        spec = np.ascontiguousarray(np.column_stack((
            self.kinds, self.p_spec, self.q_spec, self.vm_set, self.q_min, self.q_max
        )), dtype=np.float64)
        if spec.shape != (self.n, 6):
            raise ValueError("invalid bus schedule shape")
        voltage = np.empty((count, self.n), dtype=np.complex128)
        injection = None if voltages_only else np.empty_like(voltage)
        side = np.empty(voltage.shape, dtype=np.int8)
        report = np.empty(count, dtype=_REPORT)
        if exact:
            if not hasattr(self._lib, "ng_pf_solve_exact"):
                raise RuntimeError("exact power flow mode requires rebuilding native-grid-ffi")
            fn = self._lib.ng_pf_solve_exact
        else:
            fn = self._lib.ng_pf_solve
        _check(fn(
            self._network.ptr, spec, None if v0 is None else v0.ctypes.data, count,
            None if cuts is None else cuts.ctypes.data, tol, max_steps, bool(reactive_limits),
            threads, voltage.ctypes.data, None if injection is None else injection.ctypes.data,
            side.ctypes.data, report.ctypes.data,
        ))
        if np.any(report["code"] == -1):
            _check(-1)
        if voltages_only:
            status = np.array([_STATUS[int(code)] for code in report["code"]])
            return PowerFlowScreen(status, report["steps"], report["mismatch"], voltage, side)
        kinds_all = np.empty((count, self.n), dtype=self.kinds.dtype)
        kinds_all[:] = self.kinds
        q_all = np.empty((count, self.n), dtype=np.float64)
        q_all[:] = self.q_spec
        if reactive_limits:
            r_idx, c_idx = np.nonzero(side)
            if r_idx.size:
                kinds_all[r_idx, c_idx] = 1
                q_all[r_idx, c_idx] = np.where(
                    side[r_idx, c_idx] < 0, self.q_min[c_idx], self.q_max[c_idx]
                )
        codes = report["code"].tolist()
        steps_list = report["steps"].tolist()
        errs = report["mismatch"].tolist()
        return [
            PowerFlowResult(_STATUS[code], steps, err, voltage[i], injection[i], side[i], kinds_all[i], q_all[i])
            for i, (code, steps, err) in enumerate(zip(codes, steps_list, errs))
        ]

    def solve(self, *, initial=None, outage=None, tol=1e-10, max_steps=40, reactive_limits=False,
              exact=False):
        """Use a linear AC start or supply complex phasors.

        A cold intact solve can try a DC start within the remaining Newton
        step budget and prefer the root closer to scheduled slack P.
        Reactive limits apply to PV buses. The slack stays regulated.
        Pass ``exact=True`` to bypass the Woodbury outage fast path and run
        independent exact Newton.
        """
        cuts = None if outage is None else _indices([outage], self.m)
        return self._run(cuts, initial, tol, max_steps, reactive_limits, 1, exact=bool(exact))[0]

    def screen(self, cuts, base, *, threads=1, tol=1e-10, max_steps=40, reactive_limits=False,
               exact=False):
        """Solve outages in input order from one vector of base phasors.

        Pass ``exact=True`` to bypass the Woodbury fast path and run
        independent exact Newton on every contingency.
        """
        if base is None:
            raise ValueError("screening needs base phasors")
        return self._run(_indices(cuts, self.m), base, tol, max_steps, reactive_limits, threads,
                         exact=bool(exact))

    def screen_voltages(self, cuts, base, *, threads=1, tol=1e-10, max_steps=40,
                        reactive_limits=False, exact=False) -> PowerFlowScreen:
        """Return phasors and control states without allocating bus injection or schedule arrays."""
        if base is None:
            raise ValueError("screening needs base phasors")
        return self._run(_indices(cuts, self.m), base, tol, max_steps, reactive_limits, threads,
                         voltages_only=True, exact=bool(exact))

    def _sources(self, sources):
        buses = _indices(list(sources), self.n)
        return buses, _complex(list(sources.values()), len(buses))

    def impedance_sweep(self, sources, orders, buses, *, series_capacitors=(), return_error=True):
        """Return Zkk and backward errors indexed by harmonic order and bus.

        sources maps each source bus to a positive-sequence series impedance.
        Use series_capacitors for branches with capacitive series reactance.
        Other negative series legs model transformer equivalents.
        Set return_error=False to return only Zkk. This enables selected
        inversion on broad sweeps when the native-hsl feature is available.
        """
        sb, sz = self._sources(sources)
        ix = _indices(buses, self.n)
        caps = None if np.size(series_capacitors) == 0 else _indices(series_capacitors, self.m)
        h = np.ascontiguousarray(orders, dtype=np.float64)
        if h.ndim != 1 or not h.size:
            raise ValueError("expected one or more harmonic orders")
        z = np.empty((len(h), len(ix)), dtype=np.complex128)
        error = np.empty(z.shape) if return_error else None
        _check(self._lib.ng_pf_impedance(self._network.ptr, len(sb), sb, sz.ctypes.data, len(h), h,
                                         len(ix), ix, 0 if caps is None else len(caps),
                                         None if caps is None else caps.ctypes.data,
                                         z.ctypes.data, None if error is None else error.ctypes.data))
        return (z, error) if return_error else z

    def three_phase_fault(self, sources, initial, bus, fault_z=0j):
        """Return the balanced fault current and all post-fault bus voltages."""
        sb, sz = self._sources(sources)
        v0 = _complex(initial, self.n)
        idx = _indices([bus], self.n)
        out, result, err = np.empty_like(v0), np.empty(2, dtype=np.complex128), np.empty(1)
        z = complex(fault_z)
        _check(self._lib.ng_pf_fault(self._network.ptr, len(sb), sb, sz.ctypes.data, v0.ctypes.data,
                                     int(idx[0]), z.real, z.imag, out.ctypes.data,
                                     result.ctypes.data, err.ctypes.data))
        return FaultResult(complex(result[0]), complex(result[1]), out, float(err[0]))

    def driving_point_impedances(self, sources, *, order=1.0, series_capacitors=()):
        """Return all-bus driving-point impedances Z_ii = (Y_bus(h)^-1)_ii.

        Uses one-pass complex selected inversion when built with native-hsl,
        falling back cleanly to native-lu otherwise.
        """
        sb, sz = self._sources(sources)
        caps = None if np.size(series_capacitors) == 0 else _indices(series_capacitors, self.m)
        h = float(order)
        z = np.empty(self.n, dtype=np.complex128)
        _check(self._lib.ng_pf_driving_point(
            self._network.ptr, len(sb), sb, sz.ctypes.data, h,
            0 if caps is None else len(caps),
            None if caps is None else caps.ctypes.data,
            z.ctypes.data,
        ))
        return z

    def all_bus_faults(self, sources, initial, fault_z=0j):
        """Return driving-point impedances Z_ii and balanced fault currents I_fault,i at every bus."""
        sb, sz = self._sources(sources)
        v0 = _complex(initial, self.n)
        z_diag = np.empty(self.n, dtype=np.complex128)
        current = np.empty(self.n, dtype=np.complex128)
        zf = complex(fault_z)
        _check(self._lib.ng_pf_all_bus_faults(
            self._network.ptr, len(sb), sb, sz.ctypes.data, v0.ctypes.data,
            zf.real, zf.imag, z_diag.ctypes.data, current.ctypes.data,
        ))
        return AllBusFaultResult(z_diag, current)
