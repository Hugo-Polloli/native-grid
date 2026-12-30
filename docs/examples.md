# Python solver examples

```python
from native_grid import (
    ArrowheadScopfSolver,
    BatchN1Solver,
    DiscreteControlHelper,
    MpBlockTridiagSolver,
    OpfSolver,
    OtsAnalyzer,
    ThermalTcrpConfig,
    VoltageTcrpConfig,
    build_mp_scenario,
    find_bridges,
    load_matpower,
    make_scopf_coupling,
)

grid, bounds, demand = load_matpower("cases/pglib_opf_case118_ieee.m")

# 1. Single-period hard AC-OPF (verified by independent pure-Rust float64 KKT auditor)
res = OpfSolver(grid, bounds).solve(demand)
assert res["ok"], res["audit"]

# 2. 2-tier elastic TCRP thermal + voltage slacks
tcrp_res = OpfSolver(
    grid,
    bounds,
    thermal_tcrp=ThermalTcrpConfig(tier1_width=50.0, tier1_slope_per_mva=5000.0, tier2_slope_per_mva=50000.0),
    voltage_tcrp=VoltageTcrpConfig(tier1_width_pu=0.02, tier1_slope_per_pu=500000.0, tier2_slope_per_pu=5000000.0, enabled=True),
).solve(demand)

# 3. Zero-rebuild Batched SIMD N-1 (first 64 non-bridge outages)
batch = BatchN1Solver(grid, bounds, n_threads=4)
base = batch.solve_base(demand)
assert base["ok"]
cuts = [e for e, is_b in enumerate(find_bridges(grid.nb, grid.f_idx, grid.t_idx)) if not is_b][:64]
n1 = batch.solve_n1(demand, base, cuts, mode=BatchN1Solver.MODE_AUTO)
print(n1["n_converged"], "of", len(cuts), "outages converged")

# 4. Exact coupled Block-Arrowhead Schur AC-SCOPF (K=4 contingencies)
cpl_gens, cpl_deltas = make_scopf_coupling(grid, mode="preventive")
scopf = ArrowheadScopfSolver(grid, bounds, demand, cuts[:4], cpl_gens, cpl_deltas, n_threads=4).solve()

# 5. Pure-Rust MP-BlockTridiag multi-period AC-OPF + BESS + ramps
sc = build_mp_scenario(grid, bounds, demand, T=24)
mp = MpBlockTridiagSolver(sc).solve()

# 6. O(|E|) AC-OTS dual sensitivity, Tarjan bridges and discrete control sensitivities
ots = OtsAnalyzer(grid)
sens = ots.first_order_sensitivity(res["point"])
disc_sens = DiscreteControlHelper(grid).sensitivities(res["point"])
```
