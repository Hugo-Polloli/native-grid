# Nodal stiffness and line switching

On the 1,888-bus RTE case, one selected inverse supplies all 1,888 price responses, 1,844 identifiable voltage responses and 2,531 line curvatures in 10.5 ms. The remaining 44 voltages can move as radial generators redistribute reactive power at unchanged cost.

Build the library with `native-hsl`. The usual 4 by 4 bus solver computes the hard AC optimum. The sensitivity calculation accepts only a point that passes the independent AC checks at 1e-6.

```python
from native_grid import read_matpower
case = read_matpower("cases/pglib_opf_case118_ieee.m", formulation="pglib")
result = case.solve(tol=1e-9)
s = case.sensitivities(result)  # accepts either the solve() result dict or result["point"]
print(s.buses[1], s.line(49, 69))
```

Bus 1 has a voltage response of -0.00073306 pu per Mvar of additional reactive demand and a price response of 0.024669 per MW of additional real demand. On the line between buses 49 and 69, an extra MVA of rating changes cost at a rate of -31.52445 per MVA. Its switching curvature is 4468.58 in original cost units per squared admittance multiplier.

The keys in `s.buses` are the original bus numbers. The endpoint lookup works in either direction. For parallel lines it reports the available zero-based MATPOWER rows so the caller can select one with `s.lines[row]`. Offline equipment is absent. `s.ranked_openings` excludes bridges and undefined opening scores.

Each line exposes the first derivative `d_cost_d_admittance_scale` and second derivative `switching_curvature` for the same multiplier. Reducing the multiplier from one to zero gives the local second-order estimate `predicted_delta_cost = 0.5 * switching_curvature - d_cost_d_admittance_scale`. Treat `s.ranked_openings` and `predicted_delta_cost` strictly as a **shortlist to re-solve**: a local expansion at `z = 1` assumes the active constraint set stays fixed and cannot predict active-set switches, newly binding limits, or post-outage infeasibility across a large finite topology change. On `1888_rte`, re-solving the top candidates reverses the order of the first two lines (see [security.md](security.md)).

For calculations on per-unit arrays, use the lower-level interface.

```python
from native_grid import OpfSolver, OtsAnalyzer, load_matpower

g, bounds, demand = load_matpower("cases/pglib_opf_case1888_rte.m")
result = OpfSolver(g, bounds).solve(demand, tol=1e-8)
assert result["ok"]
s = OtsAnalyzer(g).second_order_sensitivity(result["point"], demand, bounds)
price_per_mw2 = s["d_lmp_d_p"] / g.base_mva**2
voltage_per_mvar = s["d_vm_d_q"] / g.base_mva
best = s["ranking"][:10]
```

A positive load change increases demand. For a cost in currency per hour, the two physical units are currency per hour per MW squared and per-unit voltage per Mvar. Branch indices refer to the original order of in-service branches, starting at zero. Rust callers pass `native_grid_ots::curvature::HardPoint` the same tables as the hard AC auditor.

## Calculation

Keep the binding constraints fixed. With power balance written as generation minus demand minus network injection, the price is the negative of its multiplier times the objective scale. The matrix K consists of the scaled Lagrangian Hessian, the active constraint Jacobian and its transpose. Remove variables fixed by active bounds. Eliminate free generators with positive quadratic cost by a diagonal Schur term. A free linear generator fixes the derivative of its active price to zero. A free reactive generator does the same for its reactive price.

The factorization uses zero static regularization, no barrier and no primal or dual damping. With Z equal to the inverse on the remaining independent coordinates, the outputs are

- `d_lmp_d_p[i] = -scale * Z[lambda_Pi, lambda_Pi]`
- `d_vm_d_q[i] = Z[Vi, lambda_Qi]`

The capacity derivative uses the same active constraints. For a common per-unit rating R, both terminals contribute through `S² - R² <= 0`. The cost derivative is `-2 R scale (mu_from + mu_to)` per unit of rating. Divide by base MVA for the physical derivative. An inactive finite rating gives zero. Unrated lines and incompatible rating changes give NaN. When both ends bind, the sum of the multipliers can be unique even if their split is arbitrary.

Multiply all four complex admittance stamps of a branch by z, with its MVA rating and angle limits held fixed. At z = 1 the first cost derivative is the partial derivative of the Lagrangian with respect to z. The second derivative in original cost units is

```text
curvature = scale * (L_zz - L_zx Z L_xz)
```

Here x includes the active multipliers. Each mixed derivative touches only the endpoints and the branch constraints. Structural zeros request these local inverse entries. The ranking sorts the local estimate `-g_adm + curvature/2` in ascending order and skips bridges and unavailable scores to produce a shortlist of switching candidates. Because opening a line is a large finite change that can alter the active set or make the post-outage AC-OPF infeasible, always re-solve shortlisted candidates with the hard AC-OPF solver rather than treating the local quadratic estimate as an achieved cost saving or feasibility guarantee.

## Identifiability

A lossless radial generator with free voltage, angle and reactive output can vary its upstream reactive flow at constant real power. For a group at a common parent only the total reactive flow matters. The calculation retains one voltage for that total, or none if the parent already has free reactive generation. It flags every voltage whose response depends on the arbitrary split.

The same freedom can span an intermediate junction between two reactive sources. On a lossy branch a zero-cost generator with free active and reactive output can control both terminal powers at its parent. When several such units share a parent, the rest of the grid determines only the two totals.

At fixed leaf voltage, two independent limits can fix both relative angle and parent voltage. Other such leaves at the same parent repeat a parent-voltage equation. Identical parallel ratings and identical fixed-voltage PQ paths can also repeat an equation. The calculation drops the dependent rows and withholds responses that would perturb one copy alone. Two binding end ratings on a series element keep the same voltage ratio under common admittance scaling, so that line response remains available.

For other multiplier dependencies, zero pivots identify candidate rows to remove. A solve on the retained principal submatrix reconstructs a vector with a unit coefficient on one omitted row and zeros on the other omissions. The solver checks the combination against every original equation to a relative tolerance of 1e-12, using the sum of absolute contributions in each equation as its scale. It withholds responses that project onto the verified nullspace. A final check requires every diagonal entry of the matrix times its selected inverse to be within 1e-6 of one.

Rust returns `None` and Python returns `NaN` for individual unavailable derivatives. Weakly active bounds and residual singularities that prevent a reliable factorization return an error. Sensitivities describe the local stationary branch. A small KKT residual alone does not establish a minimum.

## Checks and timings

The following medians cover assembly, the hard AC check, factorization, selected inversion, branch contractions and sorting. They exclude the initial AC solve. Each run uses seven measured calls after a warm-up on a Ryzen 7 9800X3D.

| Case | Dimension | Prices | Voltages | Branches | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 14 IEEE | 47 | 14 | 14 | 20 | 0.12 |
| 118 IEEE | 427 | 118 | 118 | 186 | 0.64 |
| 300 IEEE | 1,122 | 300 | 300 | 411 | 1.97 |
| 1888 RTE | 7,243 | 1,888 | 1,844 | 2,531 | 10.48 |
| 13659 PEGASE | 49,312 | 13,657 | 13,411 | 20,465 | 128.88 |

Use `benchmarks/bench_curvature.py` with one or more PGLib paths to repeat the measurement. The Rust tests include a closed-form quadratic dispatch with a binding angle limit. The Python tests compare price, voltage and slope changes with fresh AC solutions, including an active MVA limit. On RTE, direct sparse solves of the same linearized equations with a different choice of reference leaf agree with the reported responses to 1.2e-10 after division by the larger of one and the magnitude of the reference value. A separate polar Hessian assembly on RTE agrees to 6.1e-10 on the same scale.

Across 198 PGLib dispatches checked at a KKT tolerance of 1e-9, 191 yield sensitivity tables. Seven have weakly active voltage, reactive power or terminal flow limits at that precision. Tighter AC solves at 2.5e-10 resolve three of those seven at the new dispatches. On the typical and API 30,000-bus GOC cases, separate sparse LU solves of 888 derivative right-hand sides agree within 3.0e-10 on the same scale.
