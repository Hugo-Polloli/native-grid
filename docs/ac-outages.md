# AC power flow after every single branch outage on 1888 RTE

Native-grid, LightSim2Grid and PowSyBl OpenLoadFlow agree on all 2,531 outcomes, with generator voltages fixed and with reactive limits enforced. There are 1,566 converged power flows, 964 islanding outages and one connected outage that fails to converge. The failure is the line from bus 228 to bus 37, zero-based MATPOWER row 77. A converged power flow can violate operating limits.

## Wall time and memory

On a Ryzen 7 9800X3D under Windows 11 at `1e-10` pu tolerance, `native-grid`, standard `LightSim2Grid` (`NRSing_KLU` / `NROuter_KLU`), and `LightSim2Grid` with static pivoting (`NRSing_KLUStaticPivot` / `NROuter_KLUStaticPivot`) are compared over **16 interleaved rounds** in persistent worker processes after warm-up, with base-case warm start enabled on all engines (`init_from_n_powerflow = True` on LightSim2Grid so both reuse their base-case voltage and reactive-limit state). The timed loop for `native-grid` and `LightSim2Grid` is a **voltage screen**: no terminal branch flows are computed inside the timer (computing terminal flows afterward in LightSim2Grid adds roughly 90 ms for full branch flow/result extraction, or ~43 ms for `compute_power_flows()` alone at 8 workers).

| Controls | Workers | `native-grid` (s) | MiB | `LightSim2Grid (KLU)` (s) | MiB | Paired `KLU / NG` | `LightSim2Grid (KLUStaticPivot)` (s) | MiB | Paired `Static / NG` | `native-grid` wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed voltage | 1 | 0.444 | 365.6 | 1.171 | 274.6 | 2.641 | 0.946 | 276.0 | 2.134 | 16/16 (both) |
| Fixed voltage | 8 | 0.121 | 366.1 | 0.239 | 295.0 | 1.954 | 0.205 | 301.1 | 1.669 | 16/16 (both) |
| Q limits | 1 | 1.196 | 367.7 | 4.093 | 278.1 | 3.416 | 2.665 | 279.0 | 2.277 | 16/16 (both) |
| Q limits | 8 | 0.235 | 368.5 | 0.653 | 313.3 | 2.768 | 0.456 | 319.3 | 1.920 | 16/16 (both) |

`native-grid` is faster in 16/16 interleaved rounds in every configuration against both LightSim2Grid backends: at 8 workers, 1.95x faster than standard `KLU` and 1.67x faster than `KLUStaticPivot` with fixed voltages (2.64x / 2.13x at 1 worker), and 2.77x faster than standard `KLU` and 1.92x faster than `KLUStaticPivot` with reactive limits enforced (3.42x / 2.28x at 1 worker). On single-branch outages, `native-grid` factors the intact base-case Jacobian `J_0` once, shares its pruned `native-lu` factors read-only across workers, and solves 99.4% of connected fixed-voltage outages via rank-`<= 4` Woodbury updates and Broyden-accelerated Dishonest-Newton steps verified against the exact post-outage AC equations, falling back automatically to same-pivot or fresh exact Newton from the original base on ill-conditioned capacitance matrices, slow contraction, depressed-voltage roots, or large reactive-limit active-set changes (and updating Round 2+ Q-limit switches incrementally via Woodbury on the Round 1 factor). Callers can pass `exact=True` on Python `PowerFlow.solve` / `screen` / `screen_voltages` (or `Network::screen_exact` in Rust) to bypass the Woodbury fast path and run independent exact Newton. The `native-grid` timings use the full Python `pf.screen` interface (which allocates per-outage injection and schedule arrays); the lighter voltage-only `pf.screen_voltages` interface is excluded from the table.

**Standard `1e-6` tolerance check:** Across 16 interleaved rounds at 8 workers and `1e-6` pu tolerance, `native-grid` wins 16/16 rounds in both modes against both LightSim2Grid backends: with fixed voltages, 0.087 s vs 0.179 s `KLU` (paired 2.033) and 0.157 s `KLUStaticPivot` (paired 1.786); with Q limits, 0.211 s vs 0.533 s `KLU` (paired 2.510) and 0.386 s `KLUStaticPivot` (paired 1.775).

**PowSyBl OpenLoadFlow** runs a full AC security analysis (including limit checks, not just a voltage screen) and is timed separately over 3 trials per configuration, both with full 2.96M post-contingency bus-row export (used for the voltage agreement check below) and without bus-row export (`--no-bus-export`, collecting convergence status only):

| Controls | OpenLoadFlow mode | 1 worker (s) | MiB | 8 workers (s) | MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed voltage | With 2.96M bus-row export | 9.842 | 979.8 | 3.309 | 1109.1 |
| Fixed voltage | Without bus-row export | 6.834 | 387.3 | 1.395 | 665.5 |
| Q limits | With 2.96M bus-row export | 25.123 | 973.0 | 7.978 | 1178.5 |
| Q limits | Without bus-row export | 22.458 | 440.8 | 4.440 | 857.4 |

The [machine-readable results](ac-outages.csv) include ranges, paired ratios, win counts, peak working sets and maximum errors for every configuration.

## Agreement

The checker removes each circuit from the original multigraph and counts connected components, including parallel circuits. It recomputes complex currents, terminal powers and shunt injections from the original MATPOWER tables for each converged voltage vector. Each row gives the worst error over all voltage-checked engines (`native-grid`, `LightSim2Grid (KLU)`, `LightSim2Grid (KLUStaticPivot)`, and `OpenLoadFlow` with bus-row export) compared pairwise in one directory, across all worker counts, converged outages, buses and both ends of all lines. The phasor and terminal columns use absolute complex differences between every pair of runs.

| Controls | Maximum AC residual (pu) | Voltage difference (pu) | Terminal difference (MVA) | Different outcomes | Different Q sets |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed voltage | 9.937e-11 | 1.837e-11 | 1.656e-8 | 0 | 0 |
| Q limits | 9.946e-11 | 6.117e-11 | 4.003e-8 | 0 | 0 |

At the reactive bounds the checker tests both the reactive injection and the direction of the voltage error. For external solvers it recovers the control state from that solver's voltages and injections, without reading the native flags. A bus meeting the setpoint and feasible Q band within tolerance counts as regulated unless both limits coincide. Excluding the seven fixed-Q buses, between 7 and 76 buses hit a reactive limit per passing outage, with a median of 27. Enabling limits changes a phasor by as much as 0.05438 pu, on branch outage 1470.

## Model and timing boundary

- One hard AC-OPF dispatch passes the original grid audit. All runs start from its complex voltages rotated to bus 1675, the single balancing generator bus. The file's bus 1320 has no online generator. The other 279 generator buses hold scheduled active injections and regulate local voltage. The 1,608 PQ buses hold both injections. Online generators at a common bus share one aggregate capability interval.
- All engines keep the original pi circuits, fixed taps, phase shifts, end charging, shunts and constant-power loads. The slack stays regulated. The limited runs enforce aggregate reactive bounds on the other generators, including seven fixed-Q buses. Fixed-voltage runs disable the limits.
- OpenLoadFlow can disable a generator's voltage control for narrow constant Q ranges. For nonzero ranges up to 1 Mvar, the IIDM capability curve is flat at the original bounds throughout the feasible active-power interval and the scheduled target. Only a point below that interval extends the equipment range. No outage can use that point because non-slack active powers are fixed. This preserves the small bands in the original power-flow equations.
- All solvers use `1e-10` pu active and reactive tolerances in the main tables (and `1e-6` pu in the tolerance check), equal to `1e-8` MW or Mvar on the 100 MVA base. Native-grid shares 40 Newton steps across changes in the active set. The external engines use 40 as the Newton and outer-loop caps separately. LightSim2Grid 1.4.0 runs its C++ contingency analysis with both standard KLU (`NRSing_KLU` / `NROuter_KLU`) and static-pivoting KLU (`NRSing_KLUStaticPivot` / `NROuter_KLUStaticPivot`) with `init_from_n_powerflow = True`. PyPowSyBl 1.18.0 runs OpenLoadFlow 3.0.2 full security analysis with its own limit switching.
- For `native-grid` vs `LightSim2Grid` (`KLU` and `KLUStaticPivot`), all three run in persistent worker processes with a 32-row warm-up plus one full untimed screen before 16 interleaved rounds in rotating order. The timer covers assigning the outages, topology checks, solving the batch, collecting status and extracting complex voltages (a voltage screen without terminal flow computation). Native-grid receives all rows and detects islands internally; the external adapters mark the same bridges before submitting the 1,567 connected outages. No solver invents extra slack buses. Network conversion, base dispatch, independent checks and file output are outside the timer. OpenLoadFlow runs in fresh processes per configuration with a 32-row warm-up and 3 timed trials. The process peak includes imports, engine setup, output arrays and the warm-up.

## Reproduction

From the workspace root, use an empty output directory. The isolated Python environment contains the comparison packages only for this run.

```powershell
cargo build --release --locked -p native-grid-ffi --features native-lu,native-hsl
$env:PYTHONPATH = "$PWD/python"
$env:NATIVE_GRID_LIB = "$PWD/target/release/native_grid.dll"
$uv = @("uv","run","--no-project","--python","3.12","--with","pypowsybl==1.18.0","--with","lightsim2grid==1.4.0","--with","scipy==1.18.1","--with","numpy==2.4.6","--with","psutil==7.2.2","python")
& $uv[0] $uv[1..($uv.Length-1)] benchmarks/bench_pf_outages.py cases/pglib_opf_case1888_rte.m results/rte dispatch
& $uv[0] $uv[1..($uv.Length-1)] benchmarks/bench_pf_outages.py cases/pglib_opf_case1888_rte.m results/rte interleaved --threads 8 --limits --trials 16
& $uv[0] $uv[1..($uv.Length-1)] benchmarks/bench_pf_outages.py cases/pglib_opf_case1888_rte.m results/rte interleaved --threads 8 --trials 16
& $uv[0] $uv[1..($uv.Length-1)] benchmarks/bench_pf_outages.py cases/pglib_opf_case1888_rte.m results/rte interleaved --threads 1 --limits --trials 16
& $uv[0] $uv[1..($uv.Length-1)] benchmarks/bench_pf_outages.py cases/pglib_opf_case1888_rte.m results/rte interleaved --threads 1 --trials 16
& $uv[0] $uv[1..($uv.Length-1)] benchmarks/bench_pf_outages.py cases/pglib_opf_case1888_rte.m results/rte powsybl --threads 8 --limits --trials 3
& $uv[0] $uv[1..($uv.Length-1)] benchmarks/bench_pf_outages.py cases/pglib_opf_case1888_rte.m results/rte powsybl --threads 8 --limits --no-bus-export --trials 3
& $uv[0] $uv[1..($uv.Length-1)] benchmarks/check_pf_outages.py cases/pglib_opf_case1888_rte.m results/rte
```

The [driver](../benchmarks/bench_pf_outages.py) saves case and initial-phasor hashes, software versions, raw times, paired ratios and voltage arrays. The [checker](../benchmarks/check_pf_outages.py) writes a per-outage CSV and pairwise JSON report for each policy, then combines the results in `summary.csv`. The [Rust security study](security.md) starts from a separate forecast and screens 64 preselected outages before dispatch.
