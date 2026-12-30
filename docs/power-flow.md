# AC power flow and positive-sequence impedance

The solver reaches the scheduled solution on all 198 PGLib-OPF v23.07 cases, including the API and SAD variants. The largest network has 78,478 active buses. The initial state uses no solved voltage angles or load-bus magnitudes.

| Schedule and controls | Converged | Largest mismatch among passes (pu) |
|---|---:|---:|
| Audited dispatch, generator voltages fixed | 198/198 | 1.26e-10 |
| Audited dispatch, PV reactive limits enforced | 198/198 | 9.56e-11 |
| Raw file schedule and bus types | 103/198 | 8.16e-11 |

Across the limited runs the maximum reactive-control residual is 8.59e-11 per unit. Both dispatch runs recover the reference phasors within 2.25e-10 per unit. The raw schedules constitute a separate set of power-flow problems. A failed Newton solve alone does not establish infeasibility.

## Build with `native-lu`

The `native-lu` feature pulls [native-lu](https://github.com/Hugo-Polloli/native-lu) via Cargo (and `native-hsl` pulls [native-hsl](https://github.com/Hugo-Polloli/native-hsl) for one-pass complex selected inversion). The default workspace and Python wheel omit optional backends. From the repository root, build the shared library or a platform wheel.

```sh
cargo build --release --locked -p native-grid-ffi --features native-lu
uv run --script tools/build_wheel.py --feature native-lu
```

The Python API uses internal zero-based bus and in-service branch indices. A solve, an entire screen or an impedance sweep crosses the C boundary once. Newton iterations, numerical refactors, line searches and control updates run in Rust.

```python
import numpy as np
from native_grid import PowerFlow, read_matpower

case = read_matpower("cases/pglib_opf_case118_ieee.m", formulation="pglib")
point = case.solve(tol=1e-9)["point"]
assert point is not None
pf = PowerFlow(case, dispatch=point)
base = pf.solve(reactive_limits=True)
assert base.ok
cuts = pf.screen(range(12), base.voltage, threads=4, reactive_limits=True)
print([(r.status, r.iterations, r.mismatch) for r in cuts])

# Illustrative positive-sequence source impedances on the system MVA base.
sources = {int(i): 0.02 + 0.2j for i in np.flatnonzero(pf.kinds != 1)}
z, error = pf.impedance_sweep(sources, [1., 3., 5., 7.], [0, 3])
fault = pf.three_phase_fault(sources, base.voltage, bus=3)
print(fault.current, fault.voltage[3], np.max(error))
```

For a large outage list, `pf.screen_voltages(cuts, base.voltage, threads=8, reactive_limits=True)` returns one `PowerFlowScreen`. Its `voltage` and `limited` arrays are indexed by outage position and bus. Its `status`, `ok`, `iterations` and `mismatch` arrays have one entry per outage. This form omits the per-outage bus injections and schedule copies.

## Schedules and controls

`PowerFlow(case)` takes the raw MATPOWER generator schedule, generator voltage targets and bus types. A PV bus without generation becomes PQ. For a reference bus without an online generator, the largest aggregate online active capacity sets the new reference.

`PowerFlow(case, dispatch=point)` aggregates scheduled generation by bus. Every online generator bus except the slack controls voltage at the supplied magnitude. The controlled setpoints and net active injections are the only dispatch values needed for a cold, unlimited solve. The bus shunts belong to the network. All other powers are net injections in per unit, positive into the network.

The slack keeps a fixed voltage and balances losses. A cold start solves a reduced linear model for angles and squared voltages. If Newton stalls, a second estimate combines DC angles with bounded initial magnitudes. If the converged slack power differs materially from the schedule, a DC start can reveal a second root. The solver prefers the solution closer to scheduled slack power. Both attempts share the step budget. A supplied complex initial voltage disables this search and sets the reference angle.

The real, generally unsymmetric Jacobian differentiates complex injections with respect to angles and relative voltage magnitudes. Newton steps use a residual line search. With `reactive_limits=True`, a saturated PV bus becomes PQ at the aggregate bound. A voltage error pointing back into the feasible region releases the limit. Equal bounds stay fixed. The slack remains regulated. The result reports `limited` as -1 for lower, +1 for upper or fixed, and 0 otherwise. When a screen starts from the intact phasors, it checks the intact injection and voltage direction before reusing a PV limit. Each outage can release or add limits independently. The intact Jacobian analysis remains available when a cut changes the active set. Failed outages retain their position and return a status and NaN phasors. A converged power flow can still overload a line.

During a screen, each worker factors the intact Jacobian once and tries its sparse pivot order on subsequent Newton steps. With reactive control enabled, a regulated voltage keeps its slot with a zero step. Releasing the voltage restores the reactive balance row and the magnitude column without changing the sparsity pattern. If a pivot fails or the relative backward error exceeds 1e-12, the worker factors the current Jacobian with fresh pivots. It starts the next cut from the intact pattern. Workers take the next available cut so that groups of islanding branches do not leave cores idle.

## Impedances

At harmonic order h, source and network resistances, ideal tap ratios and phase shifts stay fixed. Positive source reactance and branch series reactance scale by h. Negative source reactance scales by 1/h. Negative branch reactance can represent a transformer equivalent. Mark actual series capacitors by branch index with `series_capacitors=[...]` to use X/h for those branches. Positive line charging and bus susceptance scale by h, negative shunt susceptances by 1/h. This is a fixed-parameter, positive-sequence model. Source impedances must be supplied separately from the MATPOWER operating point.

The complex LU solver computes columns of the inverse from `Y(h) z = e_k`, including asymmetric phase shifters. A sweep returns driving-point impedance and normwise backward error in order-by-bus arrays. The fault calculation holds pre-fault current injections fixed. For a balanced three-phase fault at k, `If = V0[k] / (Zkk + Zf)` and `V = V0 - z If`. The model omits sequence coupling, load dynamics and frequency-dependent losses.

## Reproduction

Run the scripts with the source package on `PYTHONPATH` or the local wheel installed. The first command checks the original branch terminal equations, shunts, control setpoints and slack angle with NumPy. It can reuse saved OPF arrays through `--points`. Without saved points, the scripts compute and check their own dispatch. The raw mode uses file schedules, some of which have substantial generation imbalances.

```sh
python benchmarks/bench_power_flow.py PATH_TO_CASES --modes dispatch limits
python benchmarks/bench_power_flow.py PATH_TO_CASES --modes raw
python benchmarks/bench_pf_pair.py PATH_TO_CASES/pglib_opf_case1888_rte.m PATH_TO_CASES/pglib_opf_case13659_pegase.m --powsybl --repeats 7
```

The paired benchmark additionally uses SciPy and optionally PyPowSyBl. It rotates solve order, omits one warm-up, and times initialization, Newton and the backend call with network construction and output extraction outside the clock. It verifies the equations and the distance from the same phasor solution for every timed solve. The two polar Newton solvers share the same starting model. OpenLoadFlow uses its DC initializer and maximum voltage change scaling. All use one slack, fixed taps and no reactive limits. The timed OpenLoadFlow call includes its internal network update. These are whole solver times.

On a Ryzen 7 9800X3D, seven paired trials after warm-up gave these median milliseconds. The PyPowSyBl 1.18.0 distribution used OpenLoadFlow 3.0.2 with its KLU-enabled native math library. Every solution agreed with the reference phasors within 7.1e-12 per unit. The largest independent equation mismatch in these trials was 5.4e-11 per unit.

| Grid | Native LU | SciPy SuperLU | OpenLoadFlow |
|---|---:|---:|---:|
| 1888 RTE | 12.69 | 40.85 | 78.08 |
| 13659 PEGASE | 261.93 | 812.32 | 1818.79 |

The 1888 RTE file declares a reference without generation. The matched runs use original bus 1675 and control voltage at every online generator bus. The 13659 PEGASE runs use bus 1. On this grid Newton finds multiple roots. The native and SciPy solves each use 12 steps across two starts, and OpenLoadFlow takes 15 steps.
