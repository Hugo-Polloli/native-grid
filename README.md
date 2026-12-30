# native-grid

A pure-Rust power-grid engine with Python bindings for AC optimal power flow (AC-OPF), AC power flow, full-grid N-1 screening, coupled AC-SCOPF, multi-period storage OPF, second-order sensitivities, and fault/harmonic impedances.

Parses MATPOWER v2, PGLib-OPF, and PSS/E RAW v33 directly with NumPy alone (no MATLAB, Julia, or IPOPT/HSL stack required), with optional PyPowSyBl support for XIIDM and CGMES. Every dispatch is checked by an independent float64 complex-polar KKT auditor.

- **Full 2,531-branch RTE 1888 AC N-1 voltage screen (Woodbury, 16 interleaved rounds, `1e-10` pu):** At 8 threads with Q limits, `0.235 s` vs LightSim2Grid `KLU` `0.653 s` (2.77x) and `KLUStaticPivot` `0.456 s` (1.92x), and vs PowSyBl OpenLoadFlow `4.44 s` (no bus export) / `7.98 s` (full bus-row export). With fixed voltages at 8 threads, `0.121 s` vs `0.239 s` (1.95x) and `0.205 s` (1.67x), or `0.087 s` at `1e-6` pu. At 1 thread: `0.444 s` fixed (2.64x / 2.13x) and `1.196 s` Q-limits (3.42x / 2.28x). Wins 16/16 rounds against both LightSim2Grid backends in every mode; all four engines agree on 1,566 converged, 964 islanded, and 1 nonconvergent outage within `6.1e-11 pu` ([docs/ac-outages.md](docs/ac-outages.md)).
- **Selected-inversion leverage, all-bus faults & pure-Rust security study:** All-branch DC outage leverage runs in `2.45 ms` on RTE 1888 and `16.97 ms` on PEGASE 13,659 (`6.6x` / `75.9x` vs repeated solves, [docs/branch-leverage.md](docs/branch-leverage.md)). All-bus driving-point impedances and balanced three-phase faults across all 1,888 RTE buses (including its 4 phase shifters) run in `2.98 ms` via `native-hsl` complex selected inversion + Woodbury updates (vs `208 ms` repeated LU solves). A complete pure-Rust RTE 1888 security study runs in `~303 ms` and `53 MiB` peak RAM with zero external solvers ([docs/security.md](docs/security.md)).
- **Millisecond AC-OPF & coupled SCOPF:** Hard AC-OPF in `1.24 ms` (`118_ieee`), `2.25 ms` (`300_ieee`), and `32.6 ms` (`1888_rte`); coupled SCOPF (`K=4`) in `6.85 / 7.40 ms` (`300_ieee`) and `128 ms` preventive / `77 ms` corrective\* (`1888_rte`, [docs/coupled.md](docs/coupled.md)).
- **Utility-scale verification:** **198/198** PGLib-OPF v23.07 cases passed up to **78,478 buses** for both AC-OPF (128-bit MPFR/MPC KKT `< 1e-9`) and AC power flow (`< 1.3e-10 pu`, [docs/power-flow.md](docs/power-flow.md)), plus **434/438** distinct PSS/E RAW v33 operating points up to **31,777 buses** with scheduled shunts ([docs/verification.md](docs/verification.md)).

[Quickstart](#quickstart) · [Benchmarks](#verification-and-performance) · [AC Outages](docs/ac-outages.md) · [Security Study](docs/security.md) · [Sensitivities](docs/curvature.md) · [Grid Formats](GRID_EXCHANGE.md) · [License](LICENSE)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="native-grid RTE 1888 AC N-1 and pure-Rust engine latency benchmarks" src="assets/benchmarks-light.svg">
  </picture>
</p>

## Capabilities

**Problem Specifications**
- Continuous hard AC-OPF, 2-tier elastic thermal/voltage slacks (TCRP), and per-terminal current/MVA limits (`P^2 + Q^2 <= a + b v^2`)
- [AC power flow, Woodbury low-rank N-1 screens, all-bus three-phase faults, and harmonic impedance sweeps](docs/power-flow.md) (198/198 PGLib)
- Zero-rebuild parallel hard AC N-1 screening, DC LODF/PTDF screening, and [all-branch DC outage leverage](docs/branch-leverage.md)
- [Coupled Block-Arrowhead Schur AC-SCOPF](docs/coupled.md) (preventive and ramp-bounded corrective)
- Multi-period AC-OPF with battery storage (BESS) and generator ramps (`MP-BlockTridiag`)
- `O(|E|)` AC-OTS dual sensitivities, Tarjan bridges, discrete tap/shunt controls, and [second-order nodal/switching sensitivities](docs/curvature.md)

**Native Grid Exchange Formats**
- MATPOWER v2 (`.m`) and PGLib-OPF (NumPy only, no MATLAB execution)
- Direct PSS/E revision 33 (`.raw`), including continuous and integer switched-shunt scheduling
- XIIDM, CGMES (2.4.15 / 3.0), and PSS/E dialects via optional `pypowsybl`, with branch-flow infeasibility diagnostics and offline bus-coupler studies ([GRID_EXCHANGE.md](GRID_EXCHANGE.md))

## Verification and Performance

The 1.0.0 portable wheel passes **198/198** PGLib-OPF v23.07 cases (base, API, and SAD up to 78,478 buses) under independent 128-bit MPFR/MPC KKT verification (`<= 1e-9`), matching published reference objectives to 5 significant figures on 196/198 cases.

Host-native release timings on Ryzen 7 9800X3D (8 threads for N-1 and SCOPF, audited to `KKT < 1e-6`; coupled SCOPF and sensitivities use the optional `native-hsl` feature):

| PGLib Grid | Buses / Branches | Hard AC-OPF | Hard AC N-1 (K outages) | Coupled SCOPF (K=4, unloaded) | 2nd-Order Sensitivities |
|---|---:|---:|---:|---:|---:|
| `14_ieee` | 14 / 20 | **0.25 ms** | 0.30 ms (18/19 conv) | 9.56 ms prev / 1.16 ms corr | 0.12 ms |
| `118_ieee` | 118 / 186 | **1.24 ms** | 10.40 ms (62/64 conv) | 7.94 ms prev / 5.00 ms corr | 0.64 ms |
| `300_ieee` | 300 / 411 | **2.25 ms** | 56.62 ms (60/64 conv) | **6.85 ms** prev / **7.40 ms** corr | 1.97 ms |
| `1888_rte` | 1,888 / 2,531 | **32.58 ms** | 160.25 ms (63/64 conv) | **128 ms** prev / **77 ms** corr\* | **10.5 ms** |

\* On `1888_rte` corrective SCOPF, the 77 ms run takes 0 coupled iterations because the intact optimum already satisfies all four outages with feasible recourse; preventive mode takes 45 coupled iterations ([docs/coupled.md](docs/coupled.md)).

On the 211-outage hard AC N-1 sample across these four grids, scalar, explicit SIMD, and auto dispatch converge on the same **203/211** outages, and all **8 remaining failures** are certified infeasible under PGLib limits via independent SOC and chordal SDP dual witnesses ([docs/verification.md](docs/verification.md)). Elastic TCRP, multi-period BESS, and historical SIMD sweeps live in [docs/historical_benchmarks.md](docs/historical_benchmarks.md).

## Quickstart

Build a local wheel (bundling the Python package, CLI, and portable Rust library) and solve/replay a PGLib case:

```sh
python tools/fetch_cases.py
python tools/build_wheel.py
pip install dist/native_grid-*.whl

native-grid --formulation pglib cases/pglib_opf_case118_ieee.m --solution dispatch.json
native-grid --formulation pglib --verify-solution dispatch.json cases/pglib_opf_case118_ieee.m
```

Solve AC-OPF and compute exact second-order nodal voltage/price sensitivities, capacity cost slopes, and switching curvature shortlists in 5 lines of Python (requires `native-hsl` feature for `sensitivities`):

```python
from native_grid import read_matpower

case = read_matpower("cases/pglib_opf_case118_ieee.m", formulation="pglib")
s = case.sensitivities(case.solve(tol=1e-9))  # dV/dQ, dLMP/dP, capacity slope, switching curvature
print(s.buses[1], s.line(49, 69))             # s.ranked_openings gives a shortlist to re-solve
```

Run the end-to-end pure-Rust RTE 1888 security study (~303 ms, 53 MiB RAM; see [docs/security.md](docs/security.md)):

```sh
cargo run --release --locked -p native-grid-ffi --features native-lu,native-hsl --example security -- cases/pglib_opf_case1888_rte.m
```

For lower-level APIs (`OpfSolver`, `PowerFlow`, `BatchN1Solver`, `ArrowheadScopfSolver`, `MpBlockTridiagSolver`, `DcLodfScreener`, `OtsAnalyzer`), see [docs/examples.md](docs/examples.md).

## Architecture

<details>
<summary>5-crate Rust workspace and Python package map</summary>

| Crate / Package | Role |
|---|---|
| [crates/native-grid-core](crates/native-grid-core/) | Grid/admittance types, Tarjan bridges, immutable `Arc<SymbolicPlan>`, continuous AC-OPF + elastic TCRP, independent float64 complex-polar KKT auditor |
| [crates/native-grid-scopf](crates/native-grid-scopf/) | Zero-rebuild parallel N-1 contingency engine, AC power flow/impedances, sparse DC LODF/PTDF & leverage, and coupled Block-Arrowhead Schur AC-SCOPF |
| [crates/native-grid-mp](crates/native-grid-mp/) | Multi-period AC-OPF with BESS state-of-charge and generator ramps (`MP-BlockTridiag`) |
| [crates/native-grid-ots](crates/native-grid-ots/) | `O(|E|)` AC-OTS dual sensitivities, second-order nodal/switching curvature, N-1 SC-OTS, and discrete OLTC/PST/shunt primitives |
| [crates/native-grid-ffi](crates/native-grid-ffi/) | C ABI `cdylib` (`native_grid.dll` / `libnative_grid.so`) exposing all engines |
| [python/native_grid](python/native_grid/) | `ctypes` bindings, NumPy API, MATPOWER/RAW33/IIDM importers, solution replay, and CLI |

</details>

## Build and Test

Requires stable Rust and Python 3.10+ with NumPy (add `pypowsybl>=1.18,<2`, `highspy==1.16.1`, and `gmpy2==2.2.1` for IIDM, infeasibility diagnostics, and 128-bit checks):

```sh
python tools/fetch_cases.py
cargo test --locked --workspace --release
cargo test --locked --workspace --release --all-features
cargo build --locked --release -p native-grid-ffi --features native-lu,native-hsl
PYTHONPATH=python pytest tests
```

The default workspace builds standalone with zero external solver dependencies. Optional `--features native-lu,native-hsl` (or `--all-features`) pull [native-lu](https://github.com/Hugo-Polloli/native-lu) and [native-hsl](https://github.com/Hugo-Polloli/native-hsl) directly via Cargo for AC power flow, harmonic impedances, selected-inversion leverage, sensitivities, and bordered coupled SCOPF. Source lives at [github.com/Hugo-Polloli/native-grid](https://github.com/Hugo-Polloli/native-grid). Set `NATIVE_GRID_PGLIB` for a local copy of the test cases or `NATIVE_GRID_THT` for optional RTE snapshots.

## Scope and License

Convergence and KKT checks verify a numerical stationary point of the modeled static AC network; they do not certify global optimality, transient stability, protection settings, or full N-1 operational security.

Source-available under [PolyForm Noncommercial 1.0.0](LICENSE). Contact Hugo Polloli for commercial licensing.
