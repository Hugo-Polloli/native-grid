# Host-Native Benchmark Snapshot (1.0.0)

These tables record the `native-grid` 1.0.0 timings on a Ryzen 7 9800X3D using a host-native release build (`-C target-cpu=native`). They were not re-timed for the portable 1.0.0 wheel; current 1.0.0 verification and convergence counts live in [verification.md](verification.md).

## 1. Single-Period Continuous AC-OPF (Hard and 2-Tier Elastic TCRP)

All 4/4 hard solves and 4/4 elastic TCRP solves converged and passed the independent float64 complex-polar KKT check (`kkt < 1e-6`). Thermal ratings were scaled (`0.55x` on IEEE cases, `0.80x` on `1888_rte`) in the elastic TCRP column to force active thermal overload slacks.

| PGLib Grid | Buses / Branches | Hard AC-OPF (ms) | Hard KKT | Hard Cost ($) | Elastic TCRP (ms) | Elastic KKT | Max Overload (MVA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `14_ieee` | 14 / 20 | 0.25 | 1.2e-08 | 2,178.08 | 0.27 | 5.9e-08 | 1.9 |
| `118_ieee` | 118 / 186 | 1.24 | 1.5e-07 | 97,213.61 | 5.13 | 6.6e-09 | 50.0 |
| `300_ieee` | 300 / 411 | 2.25 | 2.8e-08 | 565,219.99 | 45.93 | 7.6e-07 | 237.7 |
| `1888_rte` | 1,888 / 2,531 | 32.58 | 8.8e-07 | 1,402,530.92 | 124.77 | 7.5e-07 | 12.4 |

## 2. Zero-Rebuild Batched SIMD N-1 (8 Threads, Shared `Arc<SymbolicPlan>`)

The screen covers the first `K <= 64` non-bridge branches (19 of 20 branches on `14_ieee`, and 64 non-bridge branches on `118_ieee`, `300_ieee`, `1888_rte`). Only the converged solves (`18/19`, `62/64`, `60/64`, `63/64`) passed the float64 complex-polar KKT check (`kkt < 1e-6`); the remaining 8 contingencies are unresolved. Scalar mode was faster than SIMD-4, SIMD-8, and Auto across all four grids in this run.

| PGLib Grid | Contingencies (K) | Converged | Scalar (ms) | SIMD-4 AVX2 (ms) | SIMD-8 AVX-512 (ms) | Auto Mode (ms) | Auto ms / Cont |
|---|---:|---:|---:|---:|---:|---:|---:|
| `14_ieee` | 19 | 18 / 19 | 0.30 | 0.92 | 0.48 | 0.38 | 0.020 |
| `118_ieee` | 64 | 62 / 64 | 10.40 | 11.75 | 11.54 | 12.12 | 0.189 |
| `300_ieee` | 64 | 60 / 64 | 56.62 | 60.80 | 59.76 | 59.38 | 0.928 |
| `1888_rte` | 64 | 63 / 64 | 160.25 | 394.59 | 344.16 | 165.87 | 2.592 |

## 3. Exact Coupled Block-Arrowhead Schur AC-SCOPF (`K=4` Contingencies, 8 Threads)

All 3/3 preventive and 3/3 corrective (`10%` ramp) solves converged on `K = 4` selected non-bridge contingencies (`kkt < 1e-6`).

| PGLib Grid | Preventive (ms) | Prev Iters | Prev KKT | Prev Cost ($) | Corrective 10% (ms) | Corr Iters | Corr KKT | Corr Cost ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `14_ieee` | 9.56 | 15 | 4.6e-09 | 2,686.89 | 1.16 | 13 | 1.4e-09 | 2,599.04 |
| `118_ieee` | 10.69 | 47 | 9.6e-08 | 97,213.61 | 8.46 | 38 | 9.7e-08 | 97,213.61 |
| `300_ieee` | 20.22 | 26 | 2.2e-09 | 611,041.99 | 49.14 | 62 | 6.8e-08 | 589,356.00 |

## 4. Pure-Rust `MP-BlockTridiag` Multi-Period AC-OPF + BESS + Generator Ramps (`T=24`)

All 4/4 multi-period solves converged (`max KKT < 1e-6`, `max SoC err <= 1.8e-15`).

| PGLib Grid | Horizon (T) | BESS Units | Wall Time (ms) | Iters | Max KKT | Max SoC Err | Total Cost ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `14_ieee` | 24 | 2 | 22.12 | 15 | 5.2e-10 | 2.8e-17 | 46,114.61 |
| `118_ieee` | 24 | 6 | 38.91 | 18 | 5.4e-10 | 4.4e-16 | 2,015,853.35 |
| `300_ieee` | 24 | 10 | 104.75 | 21 | 2.3e-07 | 8.9e-16 | 11,081,025.23 |
| `1888_rte` | 24 | 20 | 23,827.17 | 434 | 5.2e-07 | 1.8e-15 | 29,798,237.49 |

## 5. Tarjan Bridges, O(|E|) AC-OTS Dual Sensitivity and Discrete Control Sensitivities

Evaluated at the four converged hard AC-OPF points from Table 1.

| PGLib Grid | Branches | Tarjan Bridges | Tarjan Time (us) | OTS Sensitivity (us) | Discrete Envelope Sens (us) |
|---|---:|---:|---:|---:|---:|
| `14_ieee` | 20 | 1 | 34.3 | 57.2 | 51.0 |
| `118_ieee` | 186 | 9 | 18.2 | 41.1 | 37.3 |
| `300_ieee` | 411 | 89 | 23.6 | 42.6 | 38.8 |
| `1888_rte` | 2,531 | 964 | 89.0 | 132.5 | 105.8 |
