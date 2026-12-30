# DC outage leverage

On the 1,888-bus RTE case, the full branch map takes 2.45 ms with selected inversion and 16.19 ms with repeated solves. Both methods classify the same 964 islanding branches among 2,531 rows. The model uses a grounded DC matrix and the branch weights supplied to the screener.

```python
from native_grid import DcLodfScreener, read_matpower

case = read_matpower("pglib_opf_case1888_rte.m", formulation="pglib")
grid = DcLodfScreener.from_grid(case.grid)
result = grid.all_branch_leverage()
islanding = result["status"] == grid.STATUS_ISLANDING
```

For an active branch with signed incidence vector `a` and susceptance `b`, the transfer reactance is `x_kk = a^T B^-1 a`. Removing the branch has the rank-one denominator `1 - b x_kk`. Phase shifts change the injection vector and leave this derivative unchanged. Output rows retain the input branch order. Offline rows return zero reactance, zero leverage and unit denominator. Bridges have exactly unit leverage. Other branches within the configured denominator tolerance are also marked as islanding.

With the `native-hsl` feature, the solver factors the unshifted matrix once and recovers the inverse diagonal and adjacent entries. Each connected component has a separate reference. A terminal at its reference contributes zero to the quadratic form. For cancellation-prone entries the solver evaluates the same form along the two forward elimination paths. Without the feature, or with `by_solve=True`, it solves one right-hand side per active non-bridge branch.

The map preserves the signed denominator on near-islanding lines to show their distance from singularity. A full LODF column instead reports zero when the denominator cannot be used for division. If the selected factorization detects rank loss at an extreme weight ratio, the map uses the original grounded triangular solves.

An unusually stiff neighbor can hide a weaker branch when the diagonal entries of the bus matrix are summed. If the transfer magnitude times the largest incident weight exceeds 4096, the map and the column solver refine that transfer against the individual branch equations. For an approximate solution `v` of `Bu = a`, evaluating `2 a^T v - v^T B v` leaves an error quadratic in `v - u`. The two large grids in the timing table require no such solves.

## Reproducing the comparison

Run [bench_leverage.py](../benchmarks/bench_leverage.py) against the original MATPOWER files with a library built with `native-hsl`. It alternates method order and compares the maximum absolute errors in both reactance and leverage, as well as every status. Timings below are medians after warm-up on a Ryzen 7 9800X3D. They include selected factorization and output transfer. Building the shared screener takes another 1.92 ms on RTE and 17.31 ms on PEGASE.

| Case | Selected (ms) | Solves (ms) | Max absolute leverage difference |
| --- | ---: | ---: | ---: |
| 118_ieee | 0.109 | 0.091 | 2.00e-15 |
| 300_ieee | 0.465 | 0.484 | 1.84e-14 |
| 1888_rte | 2.452 | 16.185 | 4.80e-14 |
| 13659_pegase | 16.974 | 1288.220 | 1.37e-13 |

The largest absolute reactance difference is 1.56e-14 per unit. For small grids the cost of the second factorization can outweigh the savings.
