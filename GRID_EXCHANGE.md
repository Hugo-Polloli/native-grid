# Transmission grid exchange

The Python adapters build a single connected AC network through `Grid.from_pi`, solve the AC problem with `native-grid`, and reconstruct flows and nodal balance in the input units alongside the Rust KKT audit. Convergence checks a numerical stationary point of the modeled static network (not global optimality, transient stability, protection, or N-1 security).

## Local platform wheel

The wheel builder stages the Python modules and the Rust shared library together. From the native-grid root on Windows run the following in a fresh shell. The build uses Python 3.11 or later and the Rust toolchain for the host. A wheel installation needs Python 3.10 or later and NumPy.

```powershell
$env:RAYON_NUM_THREADS = '4'
uv run --no-project python tools/fetch_cases.py
uv run --script tools/build_wheel.py
$wheel = Get-Item dist/native_grid-1.0.0-py3-none-win_amd64.whl
uv run --isolated --no-project --with $wheel.FullName native-grid --formulation pglib cases/pglib_opf_case14_ieee.m
```

The build pins the Rust workspace lockfile, sets a generic x86-64 CPU target, and writes a new file without overwriting an existing wheel. Use `--out-dir` to retain distinct builds. The platform tag identifies the host. Windows x64 uses MSVC and the Linux x86-64 build path targets glibc. A local Linux wheel makes no manylinux compatibility claim. The Python interface loads the binary through `ctypes`. An explicit `NATIVE_GRID_LIB` overrides the packaged library and fails if missing. Otherwise the packaged file takes precedence over development build directories. Keep `PYTHONPATH` and `NATIVE_GRID_LIB` unset for an isolated installation test.

A direct source installation of the Python project needs a separate Rust build. The wheel needs no checkout at runtime. Add `pypowsybl>=1.18,<2` for IIDM import and `highspy==1.16.1` for the optional infeasibility analysis. The direct RAW 33 parser, MATPOWER and PGLib work with NumPy alone.

## MATPOWER and PGLib-OPF

From the repository root, build the release library and put `python` on `PYTHONPATH`. The examples use the four v23.07 files downloaded by tools/fetch_cases.py.

```powershell
$env:PYTHONPATH = (Resolve-Path python).Path
cargo build --release --locked -j 2
uv run --no-project --with numpy python -m native_grid --formulation pglib cases
```

The CLI emits a JSON record per file and returns a nonzero exit code if any file fails. Each record includes the SHA-256 digest of the bytes parsed. Use `--validate-only` for parsing, or `--solution OUTPUT.json` with a single input to create an external-order solution. Output creation fails if the destination already exists.

```python
from native_grid import read_matpower

case = read_matpower("case.m")
result = case.solve()
if result["ok"]:
    tables = result["output"]
    print(tables["objective"], tables["max_mismatch_mva"])
    print(tables["branch"][:, 13:17])  # PF, QF, PT, QT in MW and Mvar
```

For a tighter check use `--kkt-tol 1e-9` or `case.solve(tol=1e-9)`. A hard solve at 1e-7 supplies the initial point. Short interior-point restarts refine the voltages and dispatch. A price correction then reduces stationarity error with voltages and active generation fixed. Only cost-free reactive generation strictly inside its limits can absorb a small local Q mismatch. The list `refinement` records each restart, including negative IPM statuses for stopped iterations. The last iterate can pass as is, or after a price correction, only when both the source and matrix audits and the external checks succeed. The iteration field counts the seed, recorded restarts and any reported fallback iterations. `max_steps` caps each IPM call.

The default KKT report uses the normalized admittance matrix. Below 1e-7 the primary report uses the original series impedance, charging, tap and shift in degrees (`kkt_model=matpower_pi`). This keeps small charging and voltage differences separate from large admittances. Replay this check with `case.audit(result["point"], tol=1e-9)`. A refined point must also pass the ordinary matrix audit at 1e-7, reported separately as `normalized_kkt`. Roundoff in the two representations can produce different stationarity residuals on congested short lines. Both use the same generator cost scale, complementarity functions, power and equipment limits. Neither check demonstrates global optimality.

The optional [reference check](benchmarks/check_matpower.py) repeats the solve and recomputes complex currents, the Lagrangian gradient, complementarity, equipment inequalities and generation cost at 128-bit precision with MPFR and MPC. It reconstructs generator slots, angle limits and costs from the parsed source tables. It reuses the bus and equipment ordering, reference bus and objective scale. The check is independent of the native admittance matrix and numerical derivatives. It covers the imported mathematical model and does not establish a global optimum.

```powershell
uv run --no-project --with numpy --with gmpy2==2.2.1 python benchmarks/check_matpower.py cases
```

Each JSON record carries separate SHA-256 digests of the input bytes and concatenated little-endian binary64 vectors `x`, `lam_x`, `lam_g`, `angle`. The process returns nonzero on any failed native solve, measured residual at or above 1e-9, or failed cost reconciliation. The benchmark defaults to PGLib. Select `--formulation matpower` for standard MATPOWER negative-load semantics.

The parser accepts a literal [MATPOWER v2 case](https://matpower.org/docs/ref/matpower7.1/lib/caseformat.html) returning `mpc`, with finite numeric tables for `bus`, `gen`, `branch` and `gencost`. MATLAB never executes. Repeated assignments, formulas and unrecognized extensions are rejected. The adapter retains external bus numbers and zero-based maps into the original tables. Isolated buses and equipment out of service are removed from the solve. Dropped branch flows and generator injections are zero on export.

- Branches use complex off-nominal taps, line charging, bus shunts, rate A at both ends and [angle differences](https://github.com/MATPOWER/matpower/blob/master/lib/makeAang.m). Zero rate A means unlimited. Zero tap means nominal. A zero/zero angle pair is unrestricted.
- Costs are one active-power curve per generator. Supported curves include convex polynomials through degree two and convex piecewise-linear costs with end-slope extrapolation. Each linear segment adds an active increment at the same bus. Only one slot carries the device's reactive power. The output sums increments and recomputes the original MW cost.
- Reactive-cost rows, sloped generator P-Q capability curves and [constant-power-factor dispatchable loads](https://github.com/MATPOWER/matpower/blob/master/lib/makeAvl.m) fall outside the MATPOWER model supported here.
- Use `formulation="pglib"` for [PGLib-OPF Model 1](https://arxiv.org/abs/1908.02788). Negative generators then have independent P and Q bounds. The legacy `load_matpower` tuple API uses this formulation. The new reader and CLI default to MATPOWER.

The local v23.07 check covered 66 base, 66 API and 66 SAD files from [PGLib-OPF](https://github.com/power-grid-lib/pglib-opf). All 198 passed the native and external checks, with maximum KKT residual below 1e-7 and maximum complex nodal mismatch below 9.68e-6 MVA. The largest case had 78,478 active buses. The objective matched the five displayed significant figures of the [reference table](https://github.com/power-grid-lib/pglib-opf/blob/master/BASELINE.md) for 196 files. The two differences were 2,869,850.016 vs 2,869,800 on case6515_rte__sad and 9,385,711.453 vs 9,385,800 on case13659_pegase__api. The comparison uses rounded published values from a separate solver.

## Replay an exported solution

`--verify-solution` takes the original input and a saved `--solution` file. It imports the network and checks the point without running the optimizer. Specify the original formulation and IIDM equipment options. For example, the following commands save and replay one of the PGLib cases.

```powershell
$case = 'cases/pglib_opf_case14_ieee.m'
uv run --no-project --with numpy python -m native_grid --formulation pglib --kkt-tol 1e-9 --solution point.json $case
uv run --no-project --with numpy python -m native_grid --formulation pglib --verify-solution point.json $case
uv run --no-project --with numpy --with gmpy2==2.2.1 python benchmarks/check_matpower.py --verify-solution point.json $case
```

The version 1 `point` object records `x` (voltage magnitudes, angles, generator P and Q), `lam_x` (box multipliers), `lam_g` (bus P, bus Q and rated branch multipliers by terminal), and `angle` (angle-difference multipliers). Values are in the internal model's units, including per-unit powers, radian angles and cost scaling. This preserves individual slots of a piecewise-linear bid when several slots appear as a single generator in the source tables. Older exports lacking these variables cannot be replayed.

The verifier checks the input digest, model assumptions, equipment ordering, KKT conditions, source-unit values and objective. For IIDM it reconstructs the recorded current-aware voltage interval and differentiates voltage-dependent loads at the saved voltages, then evaluates their actual powers. The first-order check applies to that restricted operating model. The JSON report gives the hash of the verified solution file. A hash identifies the bytes and cannot establish authorship, elapsed time or the solver's iteration history. Replay does not cover snapshot observations or outage studies in the original log.

## Static PSS/E RAW 33 studies

Use `--formulation raw33` for explicitly populated revision 33 AC files. `read_raw33(path)` returns a study with the same dispatch, replay and screening interfaces as the IIDM adapter. This path requires NumPy and the Rust library with terminal-limit support. It reads the source bytes directly and does not require PyPowSyBl.

```powershell
uv run --no-project --with numpy python -m native_grid --formulation raw33 case.raw --solution point.json
uv run --no-project --with numpy python -m native_grid --formulation raw33 case.raw --verify-solution point.json
```

The study preserves the active bus order and uses the normal voltage limits NVLO and NVHI. It fixes unit and branch status, transformer WINDV1 and ANG1, and switched shunts at BINIT. The first active type-3 bus supplies the angle reference, or the first active bus if none is designated. Generation follows the PG target by minimizing total squared MW redispatch over the source P and Q boxes. Voltage and reactive control setpoints do not introduce additional constraints. The study treats the RAW dispatch and voltage fields as a starting point. RAW has no measured terminal flows for a snapshot audit.

By default the [RAW case header](https://ateera.org.ar/wp-content/uploads/2022/12/GuiaRef_Tba_2330.pdf#page=578) controls the ratings. For lines a positive NXFRAT selects current expressed as MVA at nominal voltage, otherwise RATEA gives apparent power in MVA. XFRRAT makes the same choice for transformer RATA1. A zero rating leaves the element unrated. Both ends are checked at the actual solved voltages.

For the [GO Challenge 1 profile](https://data.openei.org/files/6153/Challenge_1_Problem_Formulation.pdf#page=43) or [Challenge 2 profile](https://data.openei.org/files/6197/Challenge_2_Problem_Formulation.pdf#page=40), pass `--raw-go-ratings` on both solve and replay, or `go_ratings=True` to `read_raw33`. This uses current for lines and MVA for transformers even when the file header differs. It also follows the GO transformer impedance convention below when `CZ=1` records carry nonzero `NOMV1` or `NOMV2` differing from bus `BASKV`. The static study omits supplementary bidding and contingency files, so it cannot produce a GO contest score.

The transformer model places magnetizing admittance outside the tap and linearly interpolates TAB1 impedance multipliers at the given tap ratio or phase in degrees. The reader rejects missing tables and extrapolation.

The supported profile requires a complete comma-separated case with explicit section terminators, one connected active network, constant-power loads and two-winding transformers with CW, CM and WINDV2 equal to 1. Under the [PSS/E transformer specification](https://ateera.org.ar/wp-content/uploads/2022/12/GuiaRef_Tba_2330.pdf#page=577), both `CZ=1` (system MVA base) and `CZ=2` (winding MVA base `SBASE1-2`) express `R1-2` and `X1-2` on the winding nominal voltage base (`NOMV1`, `NOMV2`), defaulting to bus `BASKV` only when `NOMV` is zero. In strict header mode (`go_ratings=False`), the reader therefore rejects any nonzero `NOMV1` or `NOMV2` that differs from the connected bus base voltage for both `CZ=1` and `CZ=2`, rather than silently omitting a voltage-base conversion. In GO mode (`--raw-go-ratings` / `go_ratings=True`), both [Challenge 1 (Appendices A.2.7 and C.8)](https://data.openei.org/files/6153/Challenge_1_Problem_Formulation.pdf#page=64) and [Challenge 2 (Appendices A.2.7 and B.9)](https://data.openei.org/files/6197/Challenge_2_Problem_Formulation.pdf#page=54) treat `CZ`, `NOMV1` and `NOMV2` as unused and form transformer admittance directly from `R1-2` and `X1-2`; accordingly, GO mode accepts `CZ=1` transformers with mismatched nonnegative `NOMV1`/`NOMV2` without voltage-base rescaling and records the active count in `assumptions.cz1_nomv_mismatches`, while `CZ=2` still requires matching winding and bus voltage bases. The reader rejects omitted controls that would require guessing electrical data, nonempty DC, FACTS and other unsupported equipment sections. CKT must be unique for each unordered pair of buses across lines and transformers. Area, zone and owner data serve only as bookkeeping. Use the IIDM loader for the broader range of PSS/E dialects supported by PowSyBl. Review its conversion and chosen operating bounds separately.

The study reads only the static `.raw` file (omitting ROP, INL, supplementary JSON, and contingency files) and minimizes squared MW redispatch from `PG` rather than a full GO contest objective.

### Scheduling switched shunts

By default every active bank remains at BINIT. For an explicit operating study, `--raw-shunts continuous` selects the interval from [Challenge 1, Appendix C.9](https://data.openei.org/files/6153/Challenge_1_Problem_Formulation.pdf#page=66). The `steps` setting uses the integer blocks in [Challenge 2, section 3.4](https://data.openei.org/files/6197/Challenge_2_Problem_Formulation.pdf#page=26). Both use STAT and the contiguous block prefix up to the first zero count or increment, independently of MODSW and ADJM. This is a dispatch model of the available blocks. It does not simulate controller deadbands, switching sequences or protection logic.

The solver first projects BINIT to the chosen domain. If that fails the hard AC checks, the solver looks for overloaded connections whose removal would split the grid. It estimates the net reactive injection on each affected side at the initial voltage clipped to the bus limits. It adjusts available banks on that side to reduce the estimated imbalance. This proposal visits smaller affected areas first and caps total bus visits at the grid size. Only this estimate omits branch charging and losses.

For a separate alternative schedule, the solver places a temporary zero-MW reactive device at each bank. Its Q interval uses the available susceptance and a reference voltage. The solved voltage converts Q back to susceptance. The procedure clips that value to the interval or maps it to whole steps. It enumerates partial sums for small banks and uses bounded coordinate rounding when either partial table would exceed 4,096 entries. Every candidate must pass a new hard AC dispatch at the fixed susceptances. The KKT check applies to those fixed settings. This search gives no optimality certificate over schedules.

The solver keeps the earlier feasible settings if squared MW movement differs by at most 1e-5 MW² or 1e-10 relative. If the initial or locally repaired schedule already costs at most 1e-5 MW², the solver skips the fleet-wide proposal. This prevents changes to many banks for negligible differences in generation.

```python
from native_grid import read_raw33_shunts

banks = read_raw33_shunts("case.raw", mode="steps", go_ratings=True)
scheduled, result = banks.solve()
settings = scheduled.nominal.assumptions["raw_shunt_settings"]
same_grid = banks.at(settings)
```

The solution stores the selected per-bus susceptance in Mvar at unit voltage or the integer block counts. Pass the original rating and shunt options for replay. The verifier checks the controls against the input, rebuilds the network, and audits the stored point without optimizing. Validation alone projects BINIT and performs no dispatch.

## IIDM, CGMES and PSS/E

Install the optional `iidm` dependency or include `--with pypowsybl==1.18.0` in the uv environment. The importer accepts a physical-unit PyPowSyBl network or a path read by its [network loader](https://powsybl.readthedocs.io/projects/pypowsybl/en/stable/reference/api/pypowsybl.network.load.html). Tests cover XIIDM and PSS/E round trips of IEEE 14 and a CGMES round trip of IEEE 9. A format conversion can change the network. For example, the tested CGMES exporter symmetrizes some asymmetric charging in IEEE 14. The adapter uses the imported terminal parameters.

```python
from native_grid.iidm import read_iidm, study_switching

options = dict(
    synchronous_component=0,
    voltage_band_pu=(0.8, 1.2),
    reactive_band_mvar=(-5_000.0, 5_000.0),
)
case = read_iidm("network.xiidm", **options)
print(case.assumptions)
result = case.solve()
if result["ok"]:
    print(result["output"]["max_current_excess_a"])
else:
    diagnostics = case.diagnose()
```

The bands in this example are explicit study assumptions. They intersect existing bounds and supply missing limits. Choose one synchronous component when the source has multiple islands. The model minimizes the sum of squared deviations from generator target MW. It uses no inferred energy price.

- A separate `audit_snapshot()` uses the recorded bus phasors and terminal powers. It requires a complete solved state and reports the measured terminal flow errors and nodal imbalance, including the slack bus. A small branch error can coexist with a large slack imbalance.
- The [IIDM branch model](https://powsybl.readthedocs.io/projects/powsybl-core/en/v6.8.0/grid_model/network_subnetwork.html) includes permanent shunts, tap-dependent R, X, G and B, and phase shifts. A dangling end of a two-terminal AC branch has zero current. Eliminating that end gives an equivalent voltage-dependent shunt and can tighten the connected bus's voltage limit.
- By default the solver uses one MVA cap at both ends of a closed branch. It takes the smallest permanent apparent-power rating, current rating converted at the minimum local voltage, and active-power rating in MW. The last conversion is conservative because `|P| <= |S|`. A one-ended active limit constrains the conductance of the equivalent shunt at the live voltage. Float32 maximum denotes an unlimited rating. The physical audit recalculates both currents in amperes at the actual voltages, both apparent powers in MVA and both absolute active powers in MW. These inner bounds and the inscribed generator Q intervals can exclude other physically feasible schedules.
- For voltage-regulating static VAR compensators (SVCs), `Q = b |V_local|²` in Mvar with kV and siemens. The independent Q box intersects the available intervals at both voltage endpoints. The output checks actual susceptance. The model optimizes Q without enforcing source voltage targets. Set `control_svcs=False` to hold recorded SVC terminal powers fixed. Other SVCs, batteries and unpaired boundary lines use fixed terminal power. Converter exchanges default to measurements. Ordinary loads use their P0 and Q0 setpoints.
- Partially connected three-winding transformers, explicit grounds and voltage-angle limits are rejected. The adapter checks every connected AC terminal in the selected component against the modeled equipment and busbar sections. This also rejects converters connected to explicit IIDM DC nodes, which are missing from the conventional injection table.
- `solve()` requires a hard AC solution. `diagnose()` relaxes voltage and thermal bounds for a separate diagnostic with hard power balance. It always sets `ok=False`. `diagnostic_ok` describes only that diagnostic. `radial_voltage_conflicts()` can prove incompatibility of neighboring voltage ranges for a fixed-injection leaf.

### Transformer, tie and load models

The [PowSyBl equipment definitions](https://powsybl.readthedocs.io/projects/powsybl-core/en/latest/grid_model/network_subnetwork.html) specify three-winding transformers as three legs, each oriented from the physical bus to a common neutral. For each leg the adapter applies the current tap ratio and phase to its external voltage, `V'_k = rho_k exp(j alpha_k) V_k`. With series impedance `z_k` and the shunt inside the tap, zero net current gives `V0 = sum(V'_k / z_k) / sum(1 / z_k)`. The importer rejects a singular neutral. It preserves negative leg reactance and maps each permanent rating to its own external terminal. The default dispatch applies the conservative MVA bound at the neutral end too. With `--terminal-limits`, only the rated external end is constrained.

The neutral has no external injection or source voltage limit. Its upper bound follows from the triangle inequality for the equation above with 5% margin. The polar coordinates require a small positive lower bound of 0.0001 pu. A solution touching either artificial bound fails the audit. Source measurement counts only include physical terminals. `assumptions.transformer_stars` maps each original ID to its neutral and leg IDs. The independent tests compare the SI model with PyPowSyBl's three-transformer conversion, including a signed reactance and asymmetric shunts.

For a fully connected [paired AC tie](https://github.com/powsybl/powsybl-core/blob/c2a3c5e0ca8624cef9b7bd8bd0bfdf0356411397/iidm/iidm-api/src/main/java/com/powsybl/iidm/network/util/TieLineUtil.java), eliminating its internal boundary node adds the two series impedances and leaves each shunt at its own external terminal. The link replaces both boundary injections. Partial pairs and a nonzero shunt on a zero-impedance half are rejected.

Use `read_iidm_study(path, **options)` from `native_grid.iidm_devices` for files with ZIP or exponential loads. The CLI uses this entry point. Its `nominal` grid is an inspection model at rated voltage. Call `study.solve()` to dispatch. The low-level `read_iidm` API rejects voltage-dependent loads to prevent accidental constant-power dispatch.

The solver represents each active or reactive load curve `s(u)` in squared per-unit voltage `u`. At a trial voltage `r`, it replaces the curve by a fixed load `s(r) - r s'(r)` plus a shunt consuming `u s'(r)`. At the returned voltage it recomputes both the exact power and derivative, rechecks KKT with that tangent, and independently checks terminal currents and nodal balance with the original nonlinear loads. Exhausting the update limit yields no accepted point. `voltage_load_mva` contains solved MW and Mvar by load identifier.

A failed solve with current limits can trigger narrower voltage boxes. The trial raises the floor on each current-rated terminal by a fraction of its original voltage span and recomputes the sufficient MVA cap at that floor. The amperage limit stays fixed. `current_floor_fraction` reports a successful restriction. Its KKT residual applies to the restricted model. The reported voltage, power and current values must also satisfy the source limits. Failure of these sufficient tests cannot prove the original problem infeasible.

### Separate terminal ratings

Use `--terminal-limits` or `study.with_terminal_limits().solve()` for hard AC dispatch. Pass the same option when replaying the solution. This mode keeps the full imported voltage box. Each terminal has a separate bound on the squared apparent power in per unit.

The Python entry points `read_iidm`, `read_iidm_study`, `study_switching` and `study_couplers` also accept `terminal_limits=True`. This applies the setting at import and on each subsequent topology trial. A bus merge can change the admissible voltage interval, so the trial rebuilds the terminal bounds for that topology. The default remains the shared MVA cap.

```text
P² + Q² <= a + b v²
b = (sqrt(3) nominal_kV I_max_A / (1000 base_MVA))²
```

With a current limit alone, `a = 0` and the bound is exact for positive voltage. With an MVA limit alone, `a = (S_max_MVA / base_MVA)²` and `b = 0`. The current term contributes `-2 b v` to the voltage derivative of the constraint and `-2 b μ` to the corresponding diagonal of the Lagrangian Hessian. The independent KKT audit includes the derivative and checks each terminal multiplier.

If one bound dominates over the whole voltage interval, only that bound is needed. If the two cross, the solver takes the chord joining the endpoint values of `min(a, b v²)` as a function of `v²`. This concave minimum lies above the chord, so the approximation can exclude feasible transfers. An absolute MW rating still imposes a sufficient MVA cap. The report counts current, constant-power, mixed and unrated ends in `assumptions.terminal_limits`. A terminal without a rating has no physical price. The diagnostic elastic solve still uses the shared MVA cap.

The low-level solver and auditor accept `terminal_limits` with shape `(ne, 4)` in original branch order. Each row contains `[a_from, b_from, a_to, b_to]`. A zero pair leaves that end unrated. The set of rated branches must match the input grid. Use the same table in `OpfSolver` and `audit_ac_opf`. Rebuild the table and solver when changing line data or voltage intervals. This mode requires the single-period hard AC model and the `NG_FEAT_TERMINAL_LIMITS` feature bit.

For PSS/E imports, [PowSyBl's conversion](https://powsybl.readthedocs.io/projects/powsybl-core/en/stable/grid_exchange_formats/psse/import.html) assigns permanent current limits to lines and two-winding transformers. The dispatch checks the converted IIDM equipment. A study that treats a transformer's RAW rating as a fixed MVA limit needs a separate check in those units.

### Optional exchange assumptions

- `--solved-controls` or `solved_controls=True` selects tap positions and shunt section counts from the stored load flow where available. Otherwise the input settings stay in effect. The adapter uses [PowSyBl's dedicated copy operation](https://powsybl.readthedocs.io/projects/pypowsybl/en/stable/_modules/pypowsybl/network/impl/network.html) on its private import. It verifies every resulting position and records changed devices across the imported network in `assumptions.solved_controls`. Generator schedules and converter targets are unchanged. This option uses a different static state from the default import.
- `--fix-unbounded-generators` or `fix_unbounded_generators=True` holds a generator at its measured P and Q when both active bounds are unbounded in opposite directions. Missing or out-of-range measurements fail. The output lists the fixed identifiers in `assumptions.metered_generation`. Metered generators use their fixed active injection as the redispatch target, so they contribute no constant cost.
- `--hvdc-setpoints` or `hvdc_setpoints=True` uses each connected link's scheduled rectifier active power, subject to direction and limits. With converter loss fractions `a` and `b`, rectifier AC setpoint `P`, line resistance `R` and nominal DC voltage `U`, the delivered MW are `(1-b)(D - R(D/U)^2)` with `D=(1-a)P`, following [PowSyBl's implementation](https://github.com/powsybl/powsybl-core/blob/c2a3c5e0ca8624cef9b7bd8bd0bfdf0356411397/iidm/iidm-api/src/main/java/com/powsybl/iidm/network/util/HvdcUtils.java). Both converters must have connected terminals on buses in the network, even across synchronous components. This option rejects AC emulation. LCC stations consume reactive power from the given power factor. VSCs use fixed Q targets or optimize reactive injection inside the capability interval if voltage regulation is active. For a [VSC](https://github.com/powsybl/powsybl-core/blob/c2a3c5e0ca8624cef9b7bd8bd0bfdf0356411397/iidm/iidm-impl/src/main/java/com/powsybl/iidm/network/impl/VscConverterStationImpl.java), positive `local_target_q` is an injection. A positive reactive regulation setpoint on the station's own terminal is a withdrawal. The importer rejects remote reactive targets. The OPF does not enforce the voltage target. Each controllable VSC has a Q slot with zero P. Active exchange is already in the fixed bus injections. The output records both directions and the controlled devices.

### Batch results

The batch command accepts one or more files, or a directory containing XIIDM, IIDM, RAW, RAWX and CGMES ZIP files. Choose the component explicitly for a multi-island source. The optional voltage and reactive bounds below are study assumptions.

```powershell
uv run --no-project --with numpy --with pypowsybl==1.18.0 python -m native_grid --formulation iidm --component 0 --voltage-band-pu 0.8 1.2 --reactive-band-mvar -5000 5000 --solution dispatch.json network.xiidm
uv run --no-project --with numpy --with pypowsybl==1.18.0 python -m native_grid --formulation iidm --component 0 --voltage-band-pu 0.8 1.2 --reactive-band-mvar -5000 5000 --verify-solution dispatch.json network.xiidm
```

Each JSON line records the input SHA-256, component, assumptions and status. The `snapshot_audit` section reports discrepancies in the input measurements separately from solved-point residuals. When no complete operating point exists the section records that fact. A failed hard solve reports any bridge flow conflicts. It also checks fixed-injection radial voltage conflicts when no voltage-dependent loads or star buses are present. An empty list cannot establish feasibility. A failed import or solve makes the batch exit nonzero. The next file is still processed. Use `--fixed-svcs` to hold measured SVC injections or `--validate-only` to check imports without solving. No switch is operated during the batch.

For a single successful hard solve, `--solution` creates a new file. Voltage is rectangular kV. Generator and branch terminal power pairs are MW and MVAr. Positive `generation_mva` injects into a bus, opposite to IIDM's receptor convention. Positive `branch_mva` leaves a bus into a terminal. Branch arrays follow `branch_ids` order, with lines, two-winding transformers, paired ties and three-winding legs in order, terminal 1 before terminal 2 and zero flow at a disconnected end. `generators` counts all dispatch slots, including controllable SVCs and VSCs. `physical_buses` excludes the added neutrals when present. `branches` counts closed branches and `terminal_pairs` also includes one-ended branches. The export can be checked against the original equipment and admittances.

### Diagnosing an infeasible transfer

A failed IIDM command reports `radial_voltage_conflicts` and `bridge_flow_conflicts`. The library also exposes `bridge_flow_conflicts(case)` in `native_grid.iidm_diagnostics`. It can run before optimization. A bridge is a branch whose removal disconnects the network. The report identifies the terminal (1 or 2), bus and number of buses on its side of the cut.

For each of 32 unit vectors `(a, b)`, bound the least possible value of `a P + b Q` leaving that side. Sum the minimum projected injections over the imported generator boxes, subtract demand and bound the voltage-dependent shunts. Subtract an upper bound on the projected internal branch losses. Each branch contributes series power `(r + j x) |I|²` plus its two end shunts, with voltage and current referred to the same winding. Bound the series current by the voltage triangle inequality and both terminal limits, accounting for shunt current. This couples active and reactive losses even on unrated branches. An unrestricted active-loss estimate alone can hide a forced export.

The connecting branch is excluded from internal losses. Compare the lower bound with the smaller of the terminal's MVA limit and `sqrt(3) I_max V_max / 1000` for amperes and kV. Using maximum voltage lets this check detect a conflict independently of the solver's conservative conversion at minimum voltage. The output includes the separating projection and both MVA bounds, with numerical and nodal residual allowances subtracted from the lower bound. An MW-only rating cannot bound the apparent power. This screen omits that rating even when the solver uses it as an inner MVA limit.

A positive gap rules out redispatch under the selected component, topology, fixed injections, device boxes and voltage assumptions. A different generator capability model, changed boundary exchanges or a new topology may change the result. An empty list cannot establish feasibility. In particular, the test only checks single-branch cuts and finitely many directions.

### Checking a failure on a meshed grid

Install the `iidm-conflicts` extra for this optional search. It adds HiGHS 1.16.1. Use `--explain-failure` during an IIDM solve or call the two functions in `native_grid.iidm_feasibility` on an `IidmStudy`. A failed solve still exits nonzero and writes no solution. A null result is inconclusive.

```python
from native_grid.iidm_feasibility import branch_flow_conflict, verify_branch_flow_conflict

conflict = branch_flow_conflict(study, max_buses=512, time_limit_s=5)
if conflict is not None:
    check = verify_branch_flow_conflict(study, conflict["weights"])
```

The search uses the voltage drop equation from the [branch flow model](https://arxiv.org/abs/1204.4865). It omits phase consistency and relaxes the coupling between series power and current. At most `max_buses` bus balances enter the LP. For larger grids, an elastic AC solution selects a neighborhood from voltage and terminal overloads. The LP penalizes the absolute active and reactive imbalances on these buses. It treats generation and load ranges as boxes. This solve supplies candidate weights only. The time limit applies to HiGHS.

With voltages referred to the receiving side, let `W = rho² |V_i|²`, `U = |V_j|²`, `s = P + jQ` be the sending series power, `z` the series impedance and `L` the squared series current. Then `W - U - 2 Re(conj(z) s) + |z|² L = 0`. Terminal series power `t` equals `s` or `zL - s`. Adding local shunt `y` at squared voltage `w` gives power `t + conj(y) w` and squared current `L + 2 Re(y t) + |y|² w`. The current cap includes the corresponding change of base and tap ratio.

Each bus weight pair multiplies the active and reactive balances. Each closed branch has five weights for the voltage drop, the two squared terminal currents and the two active power limits. The checker recomputes these expressions with 70-digit decimal arithmetic. The lower bound comes from device boxes and rating inequalities. For an upper bound it maximizes each voltage term over its interval. The remaining series terms are bounded using `|s| <= rho Vmax sqrt(L)`, leaving a scalar quadratic in `sqrt(L)` on a bounded interval. A numerical allowance reduces the gap. A witness has to survive a nodal residual of `1e-5` per unit.

If present, `nodal_mismatch_lower_bound_mva` bounds the largest complex nodal mismatch from below for points satisfying the other imported constraints. The bound is the guarded weighted gap times the MVA base divided by the sum of the bus weight norms. It is not a load-shedding amount. The checker has no optimizer dependency. Replay the weights against the same source, component and assumptions. Changing the data can invalidate a witness. This is a numerical test of the stated static model. The generator capability and SVC boxes may exclude schedules permitted by a wider equipment model. The check allows for the stated nodal residual. It assumes exact voltage and rating limits, so a numerical iterate just outside those limits can pass a separate solver tolerance and still conflict with a small bound.

### Single-branch outage screen

Use `--formulation iidm --screen-outages` or call `screen_branch_outages(case)` in `native_grid.iidm_diagnostics`. The command also works with `--validate-only`, which skips optimization. The `outage_screen` object records the number of closed branches, all islanding outages, at most one separating inequality per detected outage and the number left unresolved. Command success refers to the requested import or intact AC solve. It says nothing about security after a contingency.

The study removes both terminals, the series element and charging of one closed AC line, paired tie or two-winding transformer at a time. Three-winding devices stay intact and are listed in `excluded_three_winding_transformers` because a full outage removes three legs together. The count excludes those legs. With voltage-dependent loads, pass the study to the screening functions. Bounds then include the range of each power term across the allowed voltages. All other equipment, loads, fixed converter exchanges, generator and SVC boxes and permanent ratings remain in force. A `balance` conflict identifies a component that cannot meet nodal balance in aggregate. A `transfer` conflict identifies a surviving bridge and terminal rating that cannot accommodate its minimum exchange. An islanding event alone does not establish a conflict. An unresolved outage needs further analysis. The screen omits emergency ratings, corrective switching, time response, dynamic stability, protection and voltage collapse.

The calculation groups branches by the fundamental cycles that contain them. Two non-bridges form a cut exactly when their cycle sets agree. A depth-first traversal compares the counts and deepest crossing ancestors of nested sets without storing a dense cycle matrix. Prefix and suffix maxima around each group bound the strongest transfer conflict after any member is removed. Tree passes account for the surviving original bridges, including the case where a different bridge removal detaches an island. Changing a topology can both remove and introduce failures, so each trial requires a new screen.

Bounds use one-sided rounding into a common integer power unit before tree summation. An absorption above every positive injection and charging contribution combined cannot participate in a positive certificate. Saturating it at that upper bound avoids losing sensitivity to a remote, unrated, very low-impedance jumper or a generator with unusually wide limits. The bus allowance is `1e-5 * base_mva` per node. The bounds use the declared voltage and thermal limits. An iterate just outside those limits can pass a numerical solve tolerance and still violate a small cut margin. These are inequalities for the imported static model, including its conservative capability boxes. They do not prove physical impossibility under every permissible representation of an IIDM file.

### Offline breaker studies

`study_switching(path, **options)` tries the original network first. If that solve fails, it screens real non-fictitious breakers adjoining an unloaded radial voltage conflict or an overloaded branch. It tests one change at a time in private IIDM variants, rejects any change in connected injection identities, rebuilds the network, and solves with hard limits. Busbar sections are topology elements. `best_trial` selects the lowest squared redispatch among successful trials. The default limit is eight trials. The study never saves an altered network or sends a switching operation. A feasible static counterfactual cannot establish that an operation is safe to perform.

For four local RTE XIIDM snapshots with the example bands, 4,652 to 4,752 measured terminals per snapshot matched the supplied phasors to within 2.51e-9 MVA. The original snapshots had maximum nodal imbalance between 1,476 and 2,187 MVA and some SVC telemetry outside nameplate limits. One original topology had a strict solution with controllable SVCs. The other three had strict solutions after one hypothetical breaker change each, one opening at an unloaded leaf and two coupler closures. Across those four solutions the maximum nodal imbalance was below 1e-5 MVA and current excess was zero. Tests reimport the variants, check in-service injections and compare the rebuilt electrical arrays. This exercise has no C3 score or certification.

### Preventive bus-coupler study

```python
from native_grid.iidm_contingencies import study_couplers

study = study_couplers(
    "network.xiidm",
    synchronous_component=0,
    voltage_band_pu=(0.8, 1.2),
    reactive_band_mvar=(-5000, 5000),
    control_svcs=True,
    max_closures=1,
    max_trials=8,
    max_post_checks=8,
)
```

The example supplies study assumptions for missing limits. Choose them for the source network. The study first needs a strict intact solution, either on the original network or after one hypothetical change from `study_switching`. If neither succeeds, `study.solution` and both screens remain `None`. The output separates this initial change from additional trials in `study.trials`.

Each additional trial closes one open, non-fictitious breaker between two live bus sections. The search ranks breakers by the number of violated cuts they cross, breaking ties by total lower-bound deficit. It keeps a closure only if the resulting system passes an intact hard AC solve, the set of flagged outage IDs strictly shrinks and the islanding set does not grow. It checks for the intended bus merge, unchanged branches and ratings, connected injections, generator targets and limits, aggregate bus shunts and demand, and the intersection of voltage limits. The search is greedy. Squared redispatch can increase, so inspect it alongside the removed conflicts. Set `max_extra_redispatch_mw2=0` to accept only closures at or below the initial intact cost, or give a nonnegative increase in MW². The same starting cost applies to every closure. Post-outage dispatches have no cost cap.

A missing conflict alone gives no credit in `study.recovered`. For up to `max_post_checks` initially flagged outages that are now unflagged and non-islanding, the study loads an independent copy, replays the accepted breaker changes and [removes the whole element](https://powsybl.readthedocs.io/projects/pypowsybl/en/stable/reference/api/pypowsybl.network.Network.remove_elements.html). This models the loss of both terminals and charging, even if opening available breakers would leave one terminal live. The study checks the remaining equipment again and requires an individually audited AC solution for each reported recovery. `study.checks` retains failed attempts. The source file stays unchanged.

By default each post-outage dispatch can differ freely from the intact one. Set `max_corrective_change_mw` to limit the absolute MW change of each generator from the final intact dispatch after the simulated closures. The check allows 0.0001 MW for numerical error. A zero cap holds active power fixed. Q remains adjustable within the same capability box. The objective remains squared MW redispatch from the input targets.

Set `corrective_bisections` to try progressively tighter bounds after an accepted post-outage solution. This is a feasibility search. The best accepted trial gives an upper bound on the peak movement needed, and failed trials establish no lower bound. Each successful check records the measured `peak_change_mw` and the imposed `change_limit_mw`, if any. This common MW limit is a sensitivity parameter. It does not represent actual unit ramp capability or a response time.

This calculation omits the switching sequence, ramp limits, relay behavior, emergency ratings and dynamics. The flag count may shrink while other, unexamined outages become infeasible. These static counterfactuals establish neither operating instructions nor N-1 security.

## Independent replay tools

Run [check_install.py](benchmarks/check_install.py) with Python 3.10 or later in a fresh wheel environment. It checks every archive entry against RECORD, compares installed modules and library bytes, invokes the installed CLI outside the source tree, replays its export and requires rejection of a modified primal vector. Set the current directory to the native-grid root and clear PYTHONPATH and NATIVE_GRID_LIB first.

~~~powershell
uv run --isolated --no-project --with $wheel.FullName python -I benchmarks/check_install.py $wheel.FullName cases/pglib_opf_case14_ieee.m
~~~

[profile33.py](benchmarks/profile33.py) independently parses the GO RAW subset. [check_exchange.py](benchmarks/check_exchange.py) takes an original input and a saved CLI export. It runs the native verifier in a new interpreter, then recomputes terminal currents and powers. RAW uses GO ratings. IIDM uses component 0, the 0.8 to 1.2 pu band, reactive fallback of +/-5,000 Mvar, controlled SVCs, fixed HVDC setpoints and fixed unbounded generators. Use the same options when producing the export. For IIDM the reconstruction shares the imported equipment model and additionally checks bus balance and limits.

~~~powershell
uv run --isolated --no-project --with $wheel.FullName python benchmarks/check_exchange.py grid.raw dispatch.json --formulation raw33 --raw-shunts steps
uv run --isolated --no-project --with $wheel.FullName --with pypowsybl==1.18.0 python benchmarks/check_exchange.py grid.xiidm dispatch.json --formulation iidm --terminal-limits
~~~

[check_raw_corpus.py](benchmarks/check_raw_corpus.py) takes explicit RAW file paths and compares both loaders in strict and GO modes. It checks import decisions and counts without solving. [bench_n1.py](benchmarks/bench_n1.py) takes PGLib file paths and reports each mode's warm latency and failed outage indices. It requires the same convergence mask in every mode and audits each returned solution.
