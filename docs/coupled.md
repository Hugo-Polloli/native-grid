# Coupled AC contingency dispatch

Four simultaneous single-line contingencies on the 1,888-bus RTE case solve in 170 ms preventive (45 coupled iterations) and 89 ms corrective (0 coupled iterations, because the intact optimum already satisfies all four outages with feasible recourse). These are medians of seven host-native solves on a Ryzen 7 9800X3D using the `native-hsl` feature. The table shows the largest independently recomputed KKT residual across those repetitions.

| Case | Outages, zero-based | Coupling | Generators | Coupled iters | Setup (ms) | Solve (ms) | KKT |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 118_ieee | 0, 1, 2, 3 | Preventive | 18 | 46 | 1.29 | 7.94 | 9.37e-8 |
| 118_ieee | 0, 1, 2, 3 | Corrective | 19 | 27 | 1.09 | 5.00 | 9.74e-8 |
| 300_ieee | 9, 10, 11, 12 | Preventive | 56 | 27 | 2.14 | 10.75 | 1.62e-8 |
| 300_ieee | 9, 10, 11, 12 | Corrective | 57 | 29 | 2.20 | 10.91 | 2.10e-8 |
| 1888_rte | 2, 3, 5, 6 | Preventive | 290 | 45 | 9.34 | 170.02 | 2.40e-8 |
| 1888_rte | 2, 3, 5, 6 | Corrective\* | 290 | 0 | 8.76 | 88.97 | 8.27e-9 |

\* On `1888_rte` corrective, the 88.97 ms run takes 0 coupled iterations because the intact optimum already satisfies all four outages with feasible corrective recourse; the time covers the intact solve and recourse verification. On an unloaded host, `bench_coupled.py` on HEAD measures 6.85 ms preventive / 7.40 ms corrective on `300_ieee` (down from 17.0 ms / 43.7 ms pre-sprint, ~2.5x / 5.9x) and 128.04 ms preventive / 77.21 ms corrective (0 coupled iterations) on `1888_rte`.

[bench_coupled.py](../benchmarks/bench_coupled.py) selects the first four non-bridges in file order. It uses unchanged line ratings, a 10% corrective ramp band, a solver tolerance of 1e-7 and a budget of eight threads. Setup includes ordering, symbolic analysis, transformer initialization and starting the workers. Solves include every auxiliary dispatch. The Python check uses the original network equations and runs outside the solver timer.

## Model and elimination

The objective is the intact dispatch cost. Each outage has its own voltage, power balance and branch constraints. Preventive mode fixes the coupled active powers to their intact values. Corrective mode bounds the changes in those powers. The RTE reference bus has no adjustable generator, so all 290 free active powers stay coupled even in preventive mode.

The intact topology supplies the symbolic 4 by 4 bus factorization for every scenario. An outaged line contributes no stamp. Parallel lines retain their individual constraints. For each numerical factorization, the solver propagates unit active-power injections along elimination-tree paths. Subtree ordering packs those columns into a contiguous interval at each row. This gives the generator transfers from `W^T D^-1 W` with `W = L^-1 E`, including the scaling on both sides. Generators on the same bus share a column.

The intact dispatch remains in the symmetric border. Both Newton directions reuse the same spatial and border factors. The optional symmetric indefinite solver can pivot across the full augmented matrix if a local pivot or the reduced system fails. Standalone builds use dense partial pivoting for the border. Neither path adds a diagonal shift to a failed border.

When preventive constraints leave no free generator, the solver starts from an intact dispatch and reduces the extra primal and dual damping as feasibility improves. For corrective cases without an adjustable generator at the reference bus it first looks for feasible recourse at the intact optimum. If each outage is feasible, zero contingency multipliers and the intact duals satisfy stationarity. On RTE this passes the coupled residual check before the first coupled Newton step. The preventive solution takes 45 coupled iterations.
