# Verification

## Windows x64, version 1.0.0

The 1.0.0 portable wheel passes 198 of 198 PGLib-OPF v23.07 inputs at a tolerance of 1e-9. The largest independently recomputed 128-bit residual is 9.7567e-10. The largest objective difference from the archived research build is +16.7971 on `case8387_pegase` (+0.0006061%), as the two builds can converge to different stationary points.

The wheel SHA-256 is `dba82180a5b54e9e26ed43f136cc5c9169c93e92f457fad6c8f65e3d62e589f3`. Installed files match all 14 Python modules and the bundled native library. All 17 command-line checks cover NumPy-only installations on CPython 3.10 through 3.14 and PyPowSyBl 1.18.0 on CPython 3.12; all 17 dispatches pass replay and all 17 modified exports fail it.

Both RAW decoders agree on 66 distinct GO Challenge 2 inputs. Strict header mode rejects 45 files with inconsistent winding voltages. GO mode loads all 66 and counts 139,393 affected active transformers across those files.

### N-1 screening

On the 211-outage sample (the first 64 non-bridge outages per grid, or all 19 on `14_ieee`), scalar, explicit SIMD lane widths and automatic selection converge on the same 203 of 211 outages. All 8 remaining cuts in this 211-outage sample are certified infeasible under the hard PGLib limits. Cut indices are zero-based in the in-service branch table.

| Grid | Sample converged | Certified infeasible cuts in sample |
| --- | ---: | --- |
| 14_ieee | 18/19 | 0 |
| 118_ieee | 62/64 | 7, 50 |
| 300_ieee | 60/64 | 62, 65, 67, 89 |
| 1888_rte | 63/64 | 77 |

With the optional `native-hsl` feature, a failed outage receives a final cold retry with scalar 1 by 1 and 2 by 2 pivots. It uses the original assembled bus matrix and accepts a Newton step only with two negative eigenvalues per bus. Damping changes in the grid solver, with zero static regularization in the factorization. The retry leaves all earlier successes untouched. Across all 2,085 non-bridge outages on these four grids (`14_ieee`: 19, `118_ieee`: 177, `300_ieee`: 322, `1888_rte`: 1,567), 2,018 converge and 67 fail; the retry preserves all 2,018 successes and adds none. It costs additional time on cases with failures.

The [independent infeasibility check](../benchmarks/verify_n1_infeasibility.py) reads the original MATPOWER records. On the 211-outage sample (8/8 failures certified infeasible under the PGLib limits), a second-order cone relaxation rules out a feasible dispatch for six cuts, and for cuts 7 and 50 of `118_ieee`, chordal semidefinite constraints imply a minimum uniform thermal overload of at least 0.1864 and 0.0301 per unit, respectively. All eight projected dual witnesses have negative upper bounds after allowing for the stationarity residual and numerical rounding; the largest bound is -0.03019.

Extending the same SOC and chordal SDP relaxations across all 2,085 non-bridge outages certifies 58 of the 67 failures as infeasible under the PGLib limits (51 by SOC and 7 by chordal SDP: `118_ieee` cuts 7, 50 and `300_ieee` cuts 187, 200, 238, 357, 370). Nine failures remain unresolved by these relaxations: `300_ieee` cuts 229, 232, 342, 372 and `1888_rte` cuts 1270, 1871, 1985, 2120, 2198.

For any feasible point with `A x + s = b` and any dual cone vector `z`, the product `s^T z` is nonnegative. Voltage and generation limits give componentwise bounds `U` on `|x|`, so `b^T z + U^T |A^T z|` is an upper bound on this product. A negative upper bound excludes feasibility of the relaxation and hence the original hard AC problem. The verification uses double precision for the network model and numerical cone tests. NumPy, SciPy and Clarabel are used only for this check.

```text
uv run --no-project --python 3.12 --with numpy --with scipy --with clarabel python benchmarks/verify_n1_infeasibility.py --cases-dir cases
```

## Methods

The standalone test suite uses four public PGLib-OPF v23.07 grids. [The downloader](../tools/fetch_cases.py) checks their SHA-256 digests against the files used here. Two additional tests read RTE snapshots when NATIVE_GRID_THT points to a directory containing one network.xiidm per subdirectory.

The [seeded adapter tests](../tests/test_adapter_properties.py) exercise 20 small networks. They vary power demand, branch orientation, terminal ratings, transformer resistance and winding voltage bases. They reconstruct power at both branch ends from source parameters and require the complex-polar KKT auditor to reject changes to voltage or price. The IIDM cases require PyPowSyBl.

[Installation checks](../benchmarks/check_install.py) compare the installed Python modules, native library, license and wheel records. They exercise the command line in a temporary directory, replay each solution and check that modifying a primal variable invalidates it. [PGLib checks](../benchmarks/check_matpower.py) recompute first-order residuals using 128-bit MPFR and MPC.

[The N-1 comparison](../benchmarks/bench_n1.py) uses eight threads and the first 64 non-bridge outages, or all if fewer. Each mode returns full points for an untimed warm-up. Every converged warm-up point must pass the independent complex-polar audit. Three subsequent calls return status without materializing solution arrays. Each call must reproduce the same per-outage convergence mask. The recorded samples exclude setup and base dispatch.
