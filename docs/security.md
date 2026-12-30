# A preventive security study on the RTE model

The 1,888-bus study takes 303 ms from reading the case to checking the last harmonic impedance. The intact dispatch costs 1,402,530.92. Holding all 290 active generator powers equal across the intact state and four outages raises the cost by 1,965.89. The largest independently recomputed KKT residual is 2.40e-8.

## Reproduction

Use the typical operations file `pglib_opf_case1888_rte.m` from PGLib-OPF v23.07. Place it in `cases/` or supply its path. From the workspace root, with the two solver checkouts described in the [build notes](../README.md), run

```text
cargo run --release --locked -p native-grid-ffi --features native-lu,native-hsl --example security -- cases/pglib_opf_case1888_rte.m
```

The example links the Rust libraries directly. It uses no Python runtime, foreign solver or saved dispatch. An optional second argument names a new directory for the numerical results. The parser accepts literal MATPOWER v2 PGLib tables with polynomial active power costs through degree two, one connected network and a single reference. It filters offline elements, retains external bus numbers and rejects executable case statements.

On Windows, [bench_security.ps1](../benchmarks/bench_security.ps1) runs the built example in fresh processes. On a Ryzen 7 9800X3D with the host-native release profile and eight workers, nine runs after one warm-up give the following medians.

| Stage | ms | Result |
| --- | ---: | --- |
| Read, build network and schedule | 4.01 | 1,888 buses, 2,531 branches, 290 online units |
| Cold AC power flow | 61.35 | 31 iterations, 62 reactive limits, mismatch 1.02e-11 pu |
| 64 AC outage flows and checks | 24.02 | 64 converged, 64 with operating violations, mismatch at most 8.32e-11 pu |
| DC leverage | 2.31 | 964 islanding branches, leverage sum within 2e-12 of 1,887 |
| Hard AC dispatch and check | 46.52 | 55 iterations, KKT 8.29e-9 |
| Nodal derivatives and line scores | 12.29 | 1,888 prices, 1,844 voltages, 1,567 non-bridge candidates |
| Preventive dispatch, including setup and all five checks | 142.86 | 45 coupled iterations, maximum active power difference 0 |
| Balanced fault and harmonic sweep | 12.47 | 18 impedances, maximum backward error 3.61e-17 |
| Full calculation | 303.11 | Range 289.42 to 326.29 ms |

The median process time including startup and shutdown is 324.21 ms. The largest observed peak working set is 52.98 MiB, sampled from the Windows peak counter every 5 ms. Calculation time excludes optional CSV output. Stage medians are taken separately.

## Operating assumptions

The file's online generators fall 2,004.715 MW short of demand. The forecast distributes the shortfall and a 1% loss allowance in proportion to upward headroom. It takes the voltage targets from online units and starts without solved angles or PQ voltages. Bus 1320 is the OPF reference but has no online generation, so bus 1675 balances the remaining PF loss error. Reactive switching remains enabled for each outage.

The screen uses the first four non-bridges in file order, then 60 evenly spaced selections from the remaining non-bridges. It chooses the set before solving. The intact forecast already exceeds a voltage limit by 0.07351 pu and a terminal rating by 519.62 MVA. Successful balance equations alone give no assurance of operational feasibility. Both optimization stages enforce the original ratings. The preventive study covers branches 2, 3, 5 and 6 only, using zero-based indices.

[DC leverage](branch-leverage.md) uses the series weight `x / (r² + x²)` without a tap correction. The AC network includes taps, charging, shunts and phase shifts. The [switching expansion](curvature.md) holds the active set fixed. A separate hard re-solve after removing branch 898 reduces the cost by 18,304.44 versus a predicted 30,112.31. Opening branch 892 reduces it by 20,108.83 versus a predicted 19,353.52. Re-solving reverses their ranking. These separate checks are outside the timed study.

The fault uses the preventive intact voltage and a bolted three-phase short at the largest active load, bus 1820. PGLib supplies no subtransient machine data. The example assumes an illustrative positive-sequence impedance of `0.01 + j0.2` pu per online generator on the system base. The resulting current magnitude is 37.41961 pu. The [impedance model](power-flow.md) samples buses 1820, 1320 and 1675 at orders 1, 3, 5, 7, 11 and 13. Negative transformer reactances scale with order. Reactor susceptances scale inversely.

## Verification and output

The timed run recomputes terminal powers directly from the branch parameters, checks active and reactive balances, tests the leverage trace and bridge map, audits the hard dispatch and all signed coupling terms, and checks the fault boundary condition. Independent offline complex-polar and sparse direct calculations give the following maximum discrepancies.

| Quantity | Comparison |
| --- | ---: |
| All 65 power flows | 8.32e-11 pu mismatch, no reactive switching discrepancies |
| All branch driving-point differences and leverage | 7.55e-15 and 1.03e-13 absolute |
| Intact and preventive stationarity, feasibility and complementarity | 2.40e-8 maximum KKT residual |
| Identifiable price and voltage responses | 5.22e-11 and 5.06e-14 scaled error |
| Line curvature | 3.63e-10 scaled error, identical top ten |
| Fault current and 18 complex impedances | 8.09e-13 and 6.37e-13 absolute |

The separate calculation uses an independently assembled active-set system. Its 30 null directions account for all 44 unavailable voltage responses. Central differences on eight buses and ten branches also check the derivative signs and scaling.

The optional CSV files have no header. Rows use in-service case order and zero-based internal indices. Powers and voltages use per unit, angles use radians, and optimization multipliers correspond to the scaled objective.

| File stem | Columns |
| --- | --- |
| `schedule` | Bus type (1 PQ, 2 PV, 3 slack), net P, net Q, voltage target, net Q bounds |
| `cuts`, `flow` | One branch index per cut. Flow rows give real and imaginary voltage and reactive state (-1 lower, 0 free, 1 upper), intact first and then one bus block per cut |
| `leverage` | Driving-point difference, leverage, denominator, status (0 active, 1 islanding, 2 offline) |
| `nodal`, `opening` | Price and voltage responses by bus. First derivative, second derivative, estimated cost change and bridge flag by branch. NaN means unavailable |
| `opf_*`, `sc0_*` through `sc4_*` | Bus rows give magnitude, angle, P and Q multipliers and two bound multipliers. Generator rows give P, Q and both bound multipliers. Line rows give both thermal multipliers and the angle multiplier, omitting the open line. Ramp rows pair generator index with the multiplier on the outage power minus intact power |
| `fault`, `postfault`, `impedance` | Fault bus and complex current, complex voltage by bus, then order, bus, complex impedance and backward error. Complex pairs are real part first |
