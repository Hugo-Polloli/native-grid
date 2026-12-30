# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Solve transmission grids. Write one independently checked JSON result per file."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .matpower import read_matpower
from .solution import verify_solution, write_solution


def _solve(case, args, report, result=None):
    if args.validate_only:
        report.update(ok=True, stage="parsed")
        return None
    if args.verify_solution:
        checked, _ = verify_solution(args.verify_solution, case, report, requested_tol=args.kkt_tol)
        report.update(checked)
        return None
    if args.kkt_tol is None:
        if result is None:
            result = case.solve()
    else:
        report["kkt_tol"] = args.kkt_tol
        result = case.solve(tol=args.kkt_tol)
        if "normalized_audit" in result:
            report["kkt_model"] = "matpower_pi"
            status = result["normalized_audit"]
            if np.isfinite(status["kkt"]):
                report["normalized_kkt"] = status["kkt"]
        for key in ("refinement", "refinement_index", "seed_iters", "price_corrections"):
            if key in result:
                report[key] = result[key]
    for key in ("current_floor_fraction", "load_updates", "refinement", "shunt_dispatches"):
        if key in result:
            report[key] = result[key]
    audit = result["audit"] or {}
    report.update(ok=result["ok"], stage="solved" if result["ok"] else "failed", iterations=result["iters"])
    if np.isfinite(audit.get("kkt", np.inf)):
        report["kkt"] = audit["kkt"]
    if not result["ok"]:
        report["reason"] = result.get("reason") or (
            "native AC solve did not return an audited point"
            if result["output"] is None
            else "solution failed the source-unit checks"
        )
    if args.solution and result["ok"]:
        return dict(result["output"], point=result["point"])
    return result["output"]


def _run_matpower(path, args, report):
    raw = path.read_bytes()
    report["input_sha256"] = hashlib.sha256(raw).hexdigest()
    case = read_matpower(raw, formulation=args.formulation)
    report.update(buses=case.grid.nb, generators=len(case.gen_rows), branches=case.grid.ne)
    output = _solve(case, args, report)
    if output is None:
        return
    for key in ("objective", "branch_losses_mw", "max_mismatch_mva", "max_violation_pu"):
        report[key] = output[key]
    if report["ok"] and args.solution:
        payload = dict(report, baseMVA=output["baseMVA"], labels=case.labels)
        for key in ("bus", "gen", "branch"):
            payload[key] = output[key].tolist()
            payload[key + "_rows"] = getattr(case, key + "_rows").tolist()
        write_solution(args.solution, payload, output["point"])


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rectangular(values):
    return np.stack((values.real, values.imag), axis=-1).tolist()


def _run_iidm(path, args, report):
    try:
        import pypowsybl as pp
    except ImportError as exc:
        raise ImportError("the iidm formulation requires the optional pypowsybl package") from exc
    from .iidm_devices import read_iidm_study

    report["input_sha256"] = _file_digest(path)
    try:
        study = read_iidm_study(
            path,
            synchronous_component=args.component,
            voltage_band_pu=args.voltage_band_pu,
            reactive_band_mvar=args.reactive_band_mvar,
            control_svcs=not args.fixed_svcs,
            hvdc_setpoints=args.hvdc_setpoints,
            fix_unbounded_generators=args.fix_unbounded_generators,
            solved_controls=args.solved_controls,
        )
    except pp.PyPowsyblError as exc:
        raise ValueError(f"unable to load IIDM network: {exc}") from exc
    if report["input_sha256"] != _file_digest(path):
        raise ValueError("input changed during IIDM import")
    if args.terminal_limits:
        study = study.with_terminal_limits()
    _run_study(study, args, report)


def _run_raw33(path, args, report):
    from .raw33 import read_raw33

    raw = path.read_bytes()
    report["input_sha256"] = hashlib.sha256(raw).hexdigest()
    if not args.raw_shunts:
        _run_study(read_raw33(raw, go_ratings=args.raw_go_ratings), args, report)
        return
    from .raw_shunts import read_raw33_shunts
    from .solution import _read_point_record

    controls = read_raw33_shunts(raw, mode=args.raw_shunts, go_ratings=args.raw_go_ratings)
    result = None
    if args.verify_solution:
        # Bind the controls, physical point and digest to one read of the file.
        payload = Path(args.verify_solution).read_bytes()
        settings = _read_point_record(payload).get("assumptions")
        if not isinstance(settings, dict) or settings.get("raw_shunt_mode") != args.raw_shunts:
            raise ValueError("solution does not match the requested RAW shunt mode")
        study = controls.at(settings.get("raw_shunt_settings"))
        args = argparse.Namespace(**{**vars(args), "verify_solution": payload})
    elif args.validate_only:
        study = controls.initial()
    else:
        study, result = controls.solve()
    _run_study(study, args, report, result)


def _run_study(study, args, report, result=None):
    case = study.nominal
    if study.loads:
        report["voltage_dependent_loads"] = [load.name for load in study.loads]
    if study.windings:
        report["physical_buses"] = case.grid.nb - len(study.windings)
    report.update(
        buses=case.grid.nb,
        generators=case.grid.ng,
        branches=case.grid.ne,
        terminal_pairs=len(case.branches.ids),
        control_svcs=args.formulation == "iidm" and not args.fixed_svcs,
        assumptions=case.assumptions,
    )
    try:
        measured = case.audit_snapshot()
    except ValueError as exc:
        report["snapshot_audit"] = {"available": False, "reason": str(exc)}
    else:
        report["snapshot_audit"] = {
            "available": True,
            "terminals": measured["measured_terminals"],
            "max_terminal_error_mva": measured["max_terminal_error_mva"],
            "max_mismatch_mva": measured["max_mismatch_mva"],
            "max_current_excess_a": measured["max_current_excess_a"],
            "max_apparent_excess_mva": measured["max_apparent_excess_mva"],
            "max_active_excess_mw": measured["max_active_excess_mw"],
            "max_svc_excess_mvar": measured["max_svc_excess_mvar"],
        }
    if args.screen_outages:
        from .iidm_diagnostics import screen_branch_outages

        report["outage_screen"] = screen_branch_outages(study)
    output = _solve(study, args, report, result)
    if not report["ok"]:
        from .iidm_diagnostics import bridge_flow_conflicts

        if not study.loads and not study.windings:
            report["radial_voltage_conflicts"] = case.radial_voltage_conflicts()
        report["bridge_flow_conflicts"] = bridge_flow_conflicts(study)
        if args.explain_failure:
            from .iidm_feasibility import branch_flow_conflict

            try:
                report["branch_flow_conflict"] = branch_flow_conflict(study)
            except (ImportError, RuntimeError, ArithmeticError) as exc:
                report["branch_flow_conflict"] = None
                report["branch_flow_error"] = str(exc)
    if output is None:
        return
    for key in (
        "squared_redispatch_mw2",
        "max_mismatch_mva",
        "max_svc_excess_mvar",
        "max_current_excess_a",
        "max_apparent_excess_mva",
        "max_active_excess_mw",
        "max_voltage_excess_pu",
    ):
        report[key] = output[key]
    if report["ok"] and args.solution:
        write_solution(
            args.solution,
            dict(
                report,
                baseMVA=case.grid.base_mva,
                bus_ids=case.bus_ids.tolist(),
                voltage_kv=_rectangular(output["voltage_kv"]),
                generator_ids=case.generator_ids.tolist(),
                generation_mva=_rectangular(output["generation_mva"]),
                voltage_load_mva={k: [v.real, v.imag] for k, v in output.get("voltage_load_mva", {}).items()},
                branch_ids=case.branches.ids.tolist(),
                branch_mva=_rectangular(output["branch_mva"]),
                branch_current_a=output["branch_current_a"].tolist(),
            ),
            output["point"],
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path, help="input files or directories of cases")
    parser.add_argument("--formulation", choices=["matpower", "pglib", "iidm", "raw33"], default="matpower")
    parser.add_argument(
        "--raw-shunts",
        choices=["continuous", "steps"],
        help="select active RAW shunts using GO block data, then solve the fixed grid",
    )
    parser.add_argument(
        "--raw-go-ratings",
        action="store_true",
        help="use GO C1/C2 current limits on lines and MVA on transformers",
    )
    parser.add_argument("--validate-only", action="store_true", help="parse and check inputs without solving")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--solution", type=Path, help="create a source-order JSON solution for one file")
    output.add_argument(
        "--verify-solution", type=Path, help="replay an exported solution against one input without solving"
    )
    parser.add_argument(
        "--kkt-tol",
        type=float,
        help="require a measured MATPOWER or PGLib KKT residual below this value (default 1e-7)",
    )
    options = parser.add_argument_group("IIDM options")
    options.add_argument("--component", type=int, help="synchronous component number")
    options.add_argument("--voltage-band-pu", type=float, nargs=2, metavar=("MIN", "MAX"))
    options.add_argument("--reactive-band-mvar", type=float, nargs=2, metavar=("MIN", "MAX"))
    options.add_argument("--fixed-svcs", action="store_true", help="keep measured SVC injections fixed")
    options.add_argument(
        "--hvdc-setpoints",
        action="store_true",
        help="use HVDC active schedules, converter losses and VSC reactive controls",
    )
    options.add_argument(
        "--fix-unbounded-generators",
        action="store_true",
        help="pin metered P and Q if both active limits are unbounded",
    )
    options.add_argument(
        "--solved-controls",
        action="store_true",
        help="use stored load-flow tap positions and shunt sections where available",
    )
    options.add_argument(
        "--terminal-limits",
        action="store_true",
        help="model each closed AC terminal with its own voltage-dependent current or power bound",
    )
    options.add_argument(
        "--screen-outages",
        action="store_true",
        help="test single-branch removals for unavoidable transfer or balance conflicts under permanent ratings",
    )
    options.add_argument(
        "--explain-failure",
        action="store_true",
        help="on a failed IIDM or RAW 33 solve, look for a checked branch-flow conflict using HiGHS",
    )
    args = parser.parse_args(argv)
    iidm = args.formulation == "iidm"
    raw33 = args.formulation == "raw33"
    if args.raw_shunts and not raw33:
        parser.error("--raw-shunts requires --formulation raw33")
    if args.raw_go_ratings and not raw33:
        parser.error("--raw-go-ratings requires --formulation raw33")
    if args.kkt_tol is not None and (iidm or raw33 or args.validate_only or not 0 < args.kkt_tol <= 1e-7):
        parser.error("--kkt-tol requires a MATPOWER or PGLib solve and a value in (0, 1e-7]")
    if not iidm and (
        args.component is not None
        or args.voltage_band_pu
        or args.reactive_band_mvar
        or args.fixed_svcs
        or args.hvdc_setpoints
        or args.fix_unbounded_generators
        or args.solved_controls
        or args.terminal_limits
    ):
        parser.error("network equipment options require --formulation iidm")
    if (args.screen_outages or args.explain_failure) and not (iidm or raw33):
        parser.error("outage and failure studies require --formulation iidm or raw33")
    if args.explain_failure and args.validate_only:
        parser.error("--explain-failure requires an IIDM or RAW 33 solve")
    suffixes = {".xiidm", ".iidm", ".raw", ".rawx", ".zip"} if iidm else {".m"}
    run = _run_iidm if iidm else _run_matpower
    if raw33:
        suffixes, run = {".raw"}, _run_raw33
    paths = []
    for path in args.cases:
        if path.is_dir():
            cases = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)
            if not cases:
                parser.error(f"no {args.formulation} files under {path}")
            paths.extend(cases)
        else:
            paths.append(path)
    if args.verify_solution and (
        len(paths) != 1 or args.validate_only or args.explain_failure or args.screen_outages
    ):
        parser.error("--verify-solution requires one source without validation-only or outage study options")
    if args.solution and (len(paths) != 1 or args.validate_only):
        parser.error("--solution requires a single case and an OPF solve")
    failed = False
    for path in paths:
        report = {"case": str(path), "formulation": args.formulation}
        try:
            run(path, args, report)
            encoded = json.dumps(report, allow_nan=False)
        except (OSError, ValueError, RuntimeError, ImportError, ArithmeticError) as exc:
            report = {key: report[key] for key in ("case", "formulation", "input_sha256") if key in report}
            report.update(ok=False, stage="error", error=str(exc))
            encoded = json.dumps(report, allow_nan=False)
        failed |= not report["ok"]
        print(encoded, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
