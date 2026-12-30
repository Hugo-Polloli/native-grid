# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Static RAW 33 measurements in source units, independent of PowSyBl."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from native_grid import read_raw33
from native_grid.__main__ import main


def case(**changes):
    rows = {
        "BUS": "101,'Feed, North',230,3,1,1,1,1,0,1.1,0.9,1.2,0.8\n27,'Remote',230,2,1,1,1,1,0,1.1,0.9,1.2,0.8",
        "LOAD": "27,'L',1,1,1,110,0,0,0,0,0,1,1,0",
        "FIXED SHUNT": "",
        "GENERATOR": "\n".join(
            f"{i},'1', {p},0,200,-200,1,0,100,0,1,0,0,1,1,100,200,0,1,1,0,0,0,0,0,0,0,1"
            for i, p in [(101, 100), (27, 0)]
        ),
        "BRANCH": "101,27,'1',0,0.08,0,90,100,120,0,0,0,0,1,1,0,1,1,0,0,0,0,0,0",
        "TRANSFORMER": "",
        "AREA": "",
        "TWO-TERMINAL DC": "",
        "VSC DC LINE": "",
        "IMPEDANCE CORRECTION": "",
        "MULTI-TERMINAL DC": "",
        "MULTI-SECTION LINE": "",
        "ZONE": "",
        "INTER-AREA TRANSFER": "",
        "OWNER": "",
        "FACTS DEVICE": "",
        "SWITCHED SHUNT": "",
        "GNE": "",
        "INDUCTION MACHINE": "",
    }
    assert changes.keys() <= rows.keys()
    rows.update(changes)
    lines = ["0, 100, 33, 0, 1, 60 / static study", "example", "AC"]
    for i, section in enumerate(rows):
        if rows[section]:
            lines.append(rows[section])
        after = f", BEGIN {list(rows)[i + 1]} DATA" if i + 1 < len(rows) else ""
        lines.append(f"0 / END OF {section} DATA" + after)
    return ("\r\n".join([*lines, "Q", ""])).encode()


def test_nominal_current_limit_solved_and_replayed_in_the_source_order(tmp_path, capsys):
    path = tmp_path / "profile.raw"
    path.write_bytes(case())
    study = read_raw33(path)
    c = study.nominal
    assert c.bus_ids.tolist() == ["101", "27"]
    np.testing.assert_array_equal(c.grid.vm_min, [0.9, 0.9])
    np.testing.assert_allclose(c.current_limit_a, 90000 / (np.sqrt(3) * 230))
    assert np.isinf(c.apparent_limit_mva).all()
    point = tmp_path / "point.json"
    args = ["--formulation", "raw33", str(path)]
    assert main([*args, "--solution", str(point), "--screen-outages"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["kkt"] < 1e-7
    values = json.loads(point.read_bytes())
    # For |I|=L the voltage phasors differ by jXL. At both voltage
    # maxima, the component parallel to I is sqrt(Vmax²-(XL/2)²).
    best = 90 * np.sqrt(1.1**2 - (0.08 * 0.9 / 2) ** 2)
    assert values["generation_mva"][0][0] == pytest.approx(best, abs=1e-4)
    assert values["generation_mva"][1][0] == pytest.approx(110 - best, abs=1e-4)
    assert values["branch_current_a"][0][0] == pytest.approx(c.current_limit_a[0, 0], abs=1e-3)
    assert values["max_mismatch_mva"] < 1e-5 and values["input_sha256"] == hashlib.sha256(case()).hexdigest()
    assert main([*args, "--verify-solution", str(point)]) == 0
    assert json.loads(capsys.readouterr().out)["stage"] == "verified"
    assert main([*args, "--raw-go-ratings", "--verify-solution", str(point)]) == 1
    assert "assumptions" in json.loads(capsys.readouterr().out)["error"]
    path.write_bytes(case().replace(b"1.1,0.9", b"1.1,0.95"))
    assert main([*args, "--verify-solution", str(point)]) == 1
    assert "input_sha256" in json.loads(capsys.readouterr().out)["error"]
    with pytest.raises(SystemExit):
        main([*args, "--voltage-band-pu", "0.8", "1.2"])
    with pytest.raises(SystemExit):
        main(["--formulation", "iidm", "--raw-go-ratings", str(path)])


def test_header_power_rating_and_explicit_go_current_have_different_transfer_limits(tmp_path, capsys):
    p = tmp_path / "ratings.raw"
    p.write_bytes(case().replace(b"33, 0, 1,", b"33, 0, 0,"))
    assert np.isinf(read_raw33(p).nominal.current_limit_a).all()
    assert np.isinf(read_raw33(p, go_ratings=True).nominal.apparent_limit_mva).all()
    with pytest.raises(TypeError, match="boolean"):
        read_raw33(p, go_ratings="False")
    for mode, limit in (([], 90), (["--raw-go-ratings"], 99)):
        file = tmp_path / f"{limit}.json"
        args = [str(p), "--formulation", "raw33", *mode]
        assert main([*args, "--solution", str(file)]) == 0
        capsys.readouterr()
        pt = json.loads(file.read_bytes())
        assert limit - 0.1 < pt["generation_mva"][0][0] <= limit + 1.0e-5
        assert main([*args, "--verify-solution", str(file)]) == 0
        assert json.loads(capsys.readouterr().out)["stage"] == "verified"


TX = "\n".join(
    [
        "101,27,0,'X',1,1,1,0.01,-0.02,2,'X',1,1,1,0,0,0,0,0,0,''",
        "0.01,0.08,100",
        "1.03,230,5,120,150,180,3,0,30,-30,1.1,0.9,7,9,0,0,0",
        "1,115",
    ]
)


def test_tap_shunt_and_impedance_correction_in_both_source_voltage_bases():
    raw = case(
        **{
            "BRANCH": "",
            "TRANSFORMER": TX,
            "IMPEDANCE CORRECTION": "9,-10,0.8,0,1,10,1.4",
            "FIXED SHUNT": "101,'1',1,2,-4",
            "SWITCHED SHUNT": "27,1,0,1,1.1,0.9,0,100,'',7.5,2,5",
        }
    ).replace(b"'Remote',230", b"'Remote',115")
    c = read_raw33(raw).nominal
    assert c.assumptions["nonunity_impedance_corrections"] == 1
    assert c.assumptions["cz1_nomv_mismatches"] == 0
    assert c.assumptions["switched_shunts_at_binit"] == 1
    np.testing.assert_allclose(c.grid.gs_pu + 1j * c.grid.bs_pu, [0.02 - 0.04j, 0.075j])
    assert np.isinf(c.current_limit_a).all()
    np.testing.assert_allclose(c.apparent_limit_mva, 120)
    np.testing.assert_allclose(c.terminal_limits, [[1.44, 0, 1.44, 0]])
    v = np.array([1.02 * np.exp(0.09j), 0.94 * np.exp(-0.03j)])
    left = v[0] / (1.03 * np.exp(1j * np.deg2rad(5)))
    i = (left - v[1]) / ((0.01 + 0.08j) * 1.2)
    expected = [left * i.conjugate() + abs(v[0]) ** 2 * (0.01 + 0.02j), -v[1] * i.conjugate()]
    np.testing.assert_allclose(c.branches.flows(v * [230, 115])[0], np.array(expected) * 100, atol=1.0e-10)
    g = c.grid
    currents = np.array(
        [
            (g.Gff[0] + 1j * g.Bff[0]) * v[0] + (g.Gft[0] + 1j * g.Bft[0]) * v[1],
            (g.Gtf[0] + 1j * g.Btf[0]) * v[0] + (g.Gtt[0] + 1j * g.Btt[0]) * v[1],
        ]
    )
    np.testing.assert_allclose(v * currents.conjugate(), expected, atol=1.0e-12)


def test_winding_base_conversion_and_transformer_current_on_each_voltage_base():
    raw = case(
        **{
            "BRANCH": "",
            "TRANSFORMER": TX.replace("'X',1,1,1,0.01", "'X',1,2,1,0.01").replace("0.08,100", "0.08,50"),
            "IMPEDANCE CORRECTION": "9,-10,1,10,1",
        }
    )
    with pytest.raises(ValueError, match="voltage bases"):
        read_raw33(raw)
    raw = raw.replace(b"'Remote',230", b"'Remote',115").replace(b"33, 0, 1,", b"33, 1, 0,")
    c = read_raw33(raw).nominal
    np.testing.assert_allclose(c.branches.z, [2 * (0.01 + 0.08j) * 115**2 / 100])
    np.testing.assert_allclose(c.current_limit_a, 120000 / (np.sqrt(3) * np.array([[230.0, 115.0]])))
    np.testing.assert_allclose(c.terminal_limits, [[0, 1.44, 0, 1.44]])
    np.testing.assert_allclose(read_raw33(raw, go_ratings=True).nominal.terminal_limits, [[1.44, 0, 1.44, 0]])
    with pytest.raises(ValueError, match="MVA base"):
        read_raw33(raw.replace(b"0.08,50", b"0.08,0"))
    # CZ=2 still rejects mismatched NOMV even in GO mode.
    with pytest.raises(ValueError, match="voltage bases"):
        read_raw33(raw.replace(b"'Remote',115", b"'Remote',230"), go_ratings=True)


def test_cz1_mismatched_nomv_strict_rejects_and_go_accepts_and_counts(tmp_path, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "profile33", Path(__file__).resolve().parents[1] / "benchmarks" / "profile33.py"
    )
    profile33 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(profile33)

    # Bus 27 has BASKV=230 while TX specifies CZ=1 with NOMV2=115.
    raw = case(**{"BRANCH": "", "TRANSFORMER": TX, "IMPEDANCE CORRECTION": "9,-10,1,10,1"})
    path = tmp_path / "cz1_nomv.raw"
    path.write_bytes(raw)

    # Strict header mode rejects mismatched NOMV under CZ=1 in both decoders.
    with pytest.raises(ValueError, match="CZ=1.*voltage bases"):
        read_raw33(raw)
    with pytest.raises(ValueError, match="CZ=1.*voltage bases"):
        profile33.parse(path)
    assert main(["--formulation", "raw33", "--validate-only", str(path)]) == 1
    assert "CZ=1" in json.loads(capsys.readouterr().out)["error"]

    # GO mode accepts CZ=1 mismatched NOMV without rescaling and counts active mismatches.
    study = read_raw33(raw, go_ratings=True)
    c = study.nominal
    assert c.assumptions["cz1_nomv_mismatches"] == 1
    np.testing.assert_allclose(c.branches.z, [(0.01 + 0.08j) * 230**2 / 100])
    parsed = profile33.parse(path, go_ratings=True)
    assert parsed["cz1_nomv_mismatches"] == 1
    assert parsed["line_current"] is True and parsed["transformer_current"] is False
    assert parsed["branch"]["T-101-27-X"]["z"] == pytest.approx(0.01 + 0.08j)

    # Solve, export and verify replay under --raw-go-ratings; reject mismatch or missing flag.
    out = tmp_path / "cz1_go.json"
    args = ["--formulation", "raw33", "--raw-go-ratings", str(path)]
    assert main([*args, "--solution", str(out)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] and rep["assumptions"]["cz1_nomv_mismatches"] == 1
    assert main([*args, "--verify-solution", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["stage"] == "verified"
    assert main(["--formulation", "raw33", "--verify-solution", str(out), str(path)]) == 1
    assert "CZ=1" in json.loads(capsys.readouterr().out)["error"]

    # Offline CZ=1 mismatch is rejected in strict mode, accepted with count 0 in GO mode.
    tx_off = TX.replace("2,'X',1,1,1,0", "2,'X',0,1,1,0")
    raw_off = case(**{"TRANSFORMER": tx_off, "IMPEDANCE CORRECTION": "9,-10,1,10,1"})
    path_off = tmp_path / "cz1_off.raw"
    path_off.write_bytes(raw_off)
    with pytest.raises(ValueError, match="CZ=1"):
        read_raw33(raw_off)
    with pytest.raises(ValueError, match="CZ=1"):
        profile33.parse(path_off)
    assert read_raw33(raw_off, go_ratings=True).nominal.assumptions["cz1_nomv_mismatches"] == 0
    assert profile33.parse(path_off, go_ratings=True)["cz1_nomv_mismatches"] == 0

    # Zero NOMV defaults to bus BASKV and is accepted with count 0 in both modes.
    raw_zero = case(
        **{
            "BRANCH": "",
            "TRANSFORMER": TX.replace("1.03,230,", "1.03,0,").replace("1,115", "1,0"),
            "IMPEDANCE CORRECTION": "9,-10,1,10,1",
        }
    )
    path_zero = tmp_path / "cz1_zero.raw"
    path_zero.write_bytes(raw_zero)
    assert read_raw33(raw_zero).nominal.assumptions["cz1_nomv_mismatches"] == 0
    assert read_raw33(raw_zero, go_ratings=True).nominal.assumptions["cz1_nomv_mismatches"] == 0
    assert profile33.parse(path_zero)["cz1_nomv_mismatches"] == 0
    assert profile33.parse(path_zero, go_ratings=True)["cz1_nomv_mismatches"] == 0

    # Negative or nonfinite NOMV is rejected in both strict and GO modes in both decoders.
    for bad_nomv, pattern in (("1,-115", "negative"), ("1,NaN", "nonfinite"), ("1,inf", "nonfinite")):
        raw_bad = case(
            **{
                "BRANCH": "",
                "TRANSFORMER": TX.replace("1,115", bad_nomv),
                "IMPEDANCE CORRECTION": "9,-10,1,10,1",
            }
        )
        path_bad = tmp_path / f"cz1_{bad_nomv.split(',')[1]}.raw"
        path_bad.write_bytes(raw_bad)
        for go in (False, True):
            with pytest.raises(ValueError, match=pattern):
                read_raw33(raw_bad, go_ratings=go)
            with pytest.raises(ValueError, match=pattern):
                profile33.parse(path_bad, go_ratings=go)

    # CZ=2 mismatch is also rejected by the independent decoder in both modes.
    raw_cz2 = case(
        **{
            "BRANCH": "",
            "TRANSFORMER": TX.replace("'X',1,1,1,0.01", "'X',1,2,1,0.01").replace("0.08,100", "0.08,50"),
            "IMPEDANCE CORRECTION": "9,-10,1,10,1",
        }
    )
    path_cz2 = tmp_path / "cz2_mm.raw"
    path_cz2.write_bytes(raw_cz2)
    for go in (False, True):
        with pytest.raises(ValueError, match="voltage bases"):
            profile33.parse(path_cz2, go_ratings=go)


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (case().replace(b"33,", b"35,", 1), "revision"),
        (case().replace(b"33, 0, 1,", b"33, 0, 0.1,"), "rating mode"),
        (case().replace(b"110,0,0", b"110,0,3"), "constant power"),
        (case().replace(b"110,0,0", b"NaN,0,0"), "nonfinite"),
        (case().replace(b"27,'L'", b"99,'L'"), "unknown"),
        (case().replace(b"27,'Remote'", b"101,'Remote'"), "duplicate"),
        (case().replace(b"101,27,'1'", b"101,101,'1'"), "self-loop"),
        (case().replace(b"101,27,'1'", b"101,27,'123'"), "circuit"),
        (case().replace(b"1.1,0.9", b"0.8,0.9"), "NVLO"),
        (case().replace(b"90,100,120", b"-90,100,120"), "negative"),
        (case(**{"TRANSFORMER": TX}).replace(b"'Remote',230", b"'Remote',115"), "correction"),
        (case(**{"TRANSFORMER": TX.replace(",0,'X',1", ",1,'X',1")}), "two windings"),
        (
            case(**{"TRANSFORMER": TX, "IMPEDANCE CORRECTION": "9,0,1,1,1"}).replace(
                b"'Remote',230", b"'Remote',115"
            ),
            "domain",
        ),
        (case(**{"VSC DC LINE": "1"}), "VSC DC LINE"),
        (case().replace(b"BEGIN LOAD", b"BEGIN BUS"), "expected"),
        (case()[:-3], "incomplete"),
        (case() + b"other", "trailing"),
    ],
)
def test_reject_unsupported_or_corrupt_records(raw, reason):
    with pytest.raises(ValueError, match=reason):
        read_raw33(raw)


def test_circuit_identifier_spans_both_directions_and_equipment_tables():
    branch = "101,27,'1',0,0.08,0,90,100,120,0,0,0,0,1,1,0,1,1,0,0,0,0,0,0"
    antiparallel = branch + "\n" + branch.replace("101,27", "27,101")
    with pytest.raises(ValueError, match="duplicate"):
        read_raw33(case(**{"BRANCH": antiparallel}))
    with pytest.raises(ValueError, match="duplicate"):
        read_raw33(
            case(**{"TRANSFORMER": TX.replace("'X'", "'1'"), "IMPEDANCE CORRECTION": "9,-10,1,10,1"}).replace(
                b"'Remote',230", b"'Remote',115"
            )
        )
    ok = read_raw33(case(**{"BRANCH": antiparallel.replace("27,101,'1'", "27,101,'2'")}))
    assert ok.nominal.branches.ids.tolist() == ["L-101-27-1", "L-27-101-2"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("mode", ["continuous", "steps"])
def test_cut_repair_moves_only_the_overloaded_side_and_replays(tmp_path, capsys, monkeypatch, mode, reverse):
    from native_grid import RawShuntStudy, read_raw33_shunts
    from native_grid.iidm_diagnostics import bridge_flow_conflicts

    # A 35 MW + 14 Mvar load and a 52 Mvar bank need at least
    # |35 + j(52 * 0.9² - 14)| MVA through a 37 * 1.1 MVA link.
    buses = ["101,'Source',230,3,1,1,1,1,0,1.1,0.9,1.2,0.8", "27,'Load',230,1,1,1,1,1,0,1.1,0.9,1.2,0.8"]
    raw = case(
        BUS="\n".join(buses[::-1] if reverse else buses),
        LOAD="27,'L',1,1,1,35,14,0,0,0,0,1,1,0",
        GENERATOR="101,'1',35,0,200,-200,1,0,100,0,1,0,0,1,1,100,200,0,1,1,0,0,0,0,0,0,0,1",
        BRANCH=("27,101" if reverse else "101,27") + ",'1',0,.08,0,37,42,45,0,0,0,0,1,1,0,1,1,0,0,0,0,0,0",
        **{"SWITCHED SHUNT": "101,1,0,1,1.1,.9,0,100,'',2,2,2\n27,1,0,1,1.1,.9,0,100,'',52,4,13"},
    )
    original = read_raw33_shunts(raw, mode=mode).initial()
    (conflict,) = bridge_flow_conflicts(original)
    assert conflict["bus"] == "27" and conflict["excess_mva_lower_bound"] > 3
    assert not original.solve()["ok"]

    # The lossless cut repair already returns to the generation target.
    def unexpected_proposal(*args):
        pytest.fail("the local repair leaves no room for a material improvement")

    monkeypatch.setattr(RawShuntStudy, "_propose", unexpected_proposal)
    inp, out = tmp_path / "overload.raw", tmp_path / "point.json"
    inp.write_bytes(raw)
    args = ["--formulation", "raw33", "--raw-shunts", mode, str(inp)]
    assert main([*args, "--solution", str(out)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["shunt_dispatches"] == 2 and record["assumptions"]["shunt_changes"] == 1
    assert record["squared_redispatch_mw2"] <= 1.0e-5
    settings = record["assumptions"]["raw_shunt_settings"]
    assert settings["101"] == ([1] if mode == "steps" else 2)
    assert settings["27"] == ([1] if mode == "steps" else pytest.approx(14))
    assert main([*args, "--verify-solution", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["stage"] == "verified"


def test_nested_conflicts_keep_the_inner_repair_when_adjusting_the_outer_bank():
    from native_grid import read_raw33_shunts
    from native_grid.iidm_diagnostics import bridge_flow_conflicts

    raw = case(
        BUS="\n".join(
            f"{i},'B{i}',230,{kind},1,1,1,1,0,1.1,.9,1.2,.8" for i, kind in [(1, 3), (2, 1), (3, 1)]
        ),
        LOAD="2,'L',1,1,1,10,32,0,0,0,0,1,1,0\n3,'L',1,1,1,12,22,0,0,0,0,1,1,0",
        GENERATOR="1,'1',22,0,200,-200,1,0,100,0,1,0,0,1,1,100,200,0,1,1,0,0,0,0,0,0,0,1",
        BRANCH="\n".join(
            f"{i},{i + 1},'1',0,.03,0,{cap},41,44,0,0,0,0,1,1,0,1,1,0,0,0,0,0,0"
            for i, cap in [(1, 26), (2, 15)]
        ),
        **{"SWITCHED SHUNT": "2,1,0,1,1.1,.9,0,100,'',0,10,5\n3,1,0,1,1.1,.9,0,100,'',0,20,5"},
    )
    controls = read_raw33_shunts(raw, mode="steps")
    initial = controls.initial()
    assert sorted(a["buses"] for a in bridge_flow_conflicts(initial)) == [1, 2]
    selected = controls._local_balance(initial)
    # The outer bank sees 32 + (22 - 20) Mvar and selects seven steps.
    assert selected.nominal.assumptions["raw_shunt_settings"] == {"2": [7], "3": [4]}
    assert not bridge_flow_conflicts(selected)
    assert selected.solve()["ok"]


@pytest.mark.parametrize("mvar", [0, 5])
def test_local_proposal_skips_a_bank_at_an_unrepresentably_small_squared_voltage(mvar):
    from native_grid import read_raw33_shunts
    from native_grid.iidm_diagnostics import bridge_flow_conflicts

    raw = case(
        BUS="101,'Feed',230,3,1,1,1,1,0,1.1,.9,1.2,.8\n27,'End',230,1,1,1,1,0,0,1.1,1e-200,1.2,.8",
        GENERATOR="101,'1',110,0,200,-200,1,0,100,0,1,0,0,1,1,100,200,0,1,1,0,0,0,0,0,0,0,1",
        LOAD=f"27,'L',1,1,1,110,{mvar},0,0,0,0,1,1,0",
        **{"SWITCHED SHUNT": "27,1,0,1,1.1,.9,0,100,'',0,10,5"},
    ).replace(b"33, 0, 1,", b"33, 0, 0,")  # MVA rating independent of the voltage floor.
    controls = read_raw33_shunts(raw, mode="continuous")
    original = controls.initial()
    assert original.nominal.assumptions["terminal_limits"]["power"] == 2
    assert bridge_flow_conflicts(original)
    assert controls._local_balance(original) is None


@pytest.mark.parametrize("failure", [ValueError, OverflowError])
def test_inconclusive_cut_does_not_prevent_independent_ac_dispatch(monkeypatch, failure):
    from native_grid import raw_shunts

    def unavailable(*args):
        raise failure("uncertain transfer bound")

    monkeypatch.setattr(raw_shunts, "_limited_bridge_areas", unavailable)
    controls = raw_shunts.read_raw33_shunts(bank_case(), mode="steps")
    selected, result = controls.solve()
    assert result["ok"] and result["output"]["max_mismatch_mva"] <= 1e-5
    assert selected.nominal.assumptions["shunt_changes"] == 1


@pytest.mark.parametrize("mode", ["continuous", "steps"])
def test_bank_proposal_leaves_an_explicitly_balanced_schedule_intact(mode, monkeypatch):
    from native_grid import RawShuntStudy, read_raw33_shunts

    raw = (
        case(**{"SWITCHED SHUNT": "27,1,0,1,1.1,.9,0,100,'',0,10,10"})
        .replace(b"'L',1,1,1,110,0,", b"'L',1,1,1,100,0,")
        .replace(b",0.08,0,90,100,120", b",0.08,0,160,180,200")
    )
    banks = read_raw33_shunts(raw, mode=mode)
    assert len(banks.devices) == 1

    def unexpected_proposal(*args):
        pytest.fail("no room for a material improvement over the initial controls")

    monkeypatch.setattr(RawShuntStudy, "_propose", unexpected_proposal)
    study, trial = banks.solve()
    assert trial["ok"] and trial["shunt_dispatches"] == 1
    assert trial["output"]["squared_redispatch_mw2"] <= 1.0e-5
    assert study.nominal.assumptions["shunt_changes"] == 0


@pytest.mark.parametrize(
    "movement, gain, changed",
    [(50.0, 0.000005, False), (50.0, 0.001, True), (2.0e6, 0.0001, False), (2.0e6, 0.001, True)],
)
def test_bank_proposal_requires_a_material_cost_change(monkeypatch, movement, gain, changed):
    from native_grid import RawShuntStudy, read_raw33_shunts

    raw = case(**{"SWITCHED SHUNT": "27,1,0,1,1.1,.9,0,100,'',0,10,10"})
    banks = read_raw33_shunts(raw, mode="steps")
    initial = banks.initial()
    other = banks.at({"27": [1]})

    # Inject deterministic dispatch costs on each side of both tolerances.
    def result(value):
        return {"ok": True, "output": {"squared_redispatch_mw2": value}}

    monkeypatch.setattr(RawShuntStudy, "initial", lambda self: initial)
    monkeypatch.setattr(type(initial), "solve", lambda self: result(movement))
    monkeypatch.setattr(RawShuntStudy, "_propose", lambda *_: (other, result(movement - gain)))
    selected, trial = banks.solve()
    assert selected is (other if changed else initial)
    assert trial["shunt_dispatches"] == 2
    assert trial["output"]["squared_redispatch_mw2"] == (movement - gain if changed else movement)


def bank_case():
    # Reactive demand cannot be supplied by the two generators alone.
    return (
        case(**{"SWITCHED SHUNT": "27,1,0,1,1.1,.9,0,100,'',0,10,10"})
        .replace(b"'L',1,1,1,110,0,", b"'L',1,1,1,110,50,")
        .replace(b",200,-200,", b",2,-2,")
    )


@pytest.mark.parametrize("mode", ["continuous", "steps"])
def test_chosen_shunts_require_a_hard_fixed_redispatch_and_replay_without_optimization(
    tmp_path, capsys, monkeypatch, mode
):
    from native_grid import read_raw33_shunts
    from native_grid.api import OpfSolver

    raw = bank_case()
    path = tmp_path / "banks.raw"
    path.write_bytes(raw)
    assert not read_raw33(raw).solve()["ok"]
    out = tmp_path / "dispatch.json"
    args = ["--formulation", "raw33", "--raw-shunts", mode, str(path)]
    assert main([*args, "--solution", str(out)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["kkt"] < 1e-7 and report["max_mismatch_mva"] <= 1.0e-5
    assert report["assumptions"]["shunt_changes"] == 1
    assert "switched_shunts_at_binit" not in report["assumptions"]
    data = json.loads(out.read_bytes())
    settings = data["assumptions"]["raw_shunt_settings"]
    assert set(settings) == {"27"}
    if mode == "steps":
        [step] = settings["27"]
        assert type(step) is int and 0 < step <= 10
        b = step * 10
    else:
        b = settings["27"]
        assert 0 < b <= 100
    # Reconstruct the Q injection independently from the bank, both
    # generators, and the receiving-end branch flow in original units.
    vm = abs(complex(*data["voltage_kv"][1])) / 230
    q = data["generation_mva"][1][1]
    incoming = data["branch_mva"][0][1][1]
    assert q + vm**2 * b - 50 - incoming == pytest.approx(0, abs=1.0e-5)
    control = read_raw33_shunts(raw, mode=mode)
    assert control.at(settings).nominal.grid.bs_pu[1] == pytest.approx(b / 100)

    def forbid(*args, **kwargs):
        pytest.fail("validation and replay must never optimize")

    monkeypatch.setattr(OpfSolver, "solve", forbid)
    assert main([*args, "--validate-only"]) == 0
    assert json.loads(capsys.readouterr().out)["stage"] == "parsed"
    assert main([*args, "--verify-solution", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["stage"] == "verified"
    other = [
        "--formulation",
        "raw33",
        "--raw-shunts",
        "steps" if mode == "continuous" else "continuous",
        str(path),
    ]
    assert main([*other, "--verify-solution", str(out)]) == 1
    assert "shunt mode" in json.loads(capsys.readouterr().out)["error"]
    for bad in [[], [11], [True], [1.5], [1]] if mode == "steps" else [True, 101, -1, "50", 1.0]:
        settings["27"] = bad
        out.write_text(json.dumps(data))
        assert main([*args, "--verify-solution", str(out)]) == 1
        assert not json.loads(capsys.readouterr().out)["ok"]


def test_bank_controls_are_bounded_by_active_block_prefix_and_keep_the_initial_model_intact():
    from native_grid import read_raw33_shunts

    raw = case(**{"SWITCHED SHUNT": "27,2,0,1,1.1,.9,0,100,'',5,2,-10,3,7,0,0,2,500"})
    continuous = read_raw33_shunts(raw, mode="continuous")
    assert continuous.devices[0].bounds == (-20.0, 21.0)
    for q in (-20, 21, 0.5):
        study = continuous.at({"27": q})
        assert study.nominal.grid.bs_pu[1] == pytest.approx(q / 100)
        assert study.nominal.shunt_siemens[1].imag == pytest.approx(q / 230**2)
    assert continuous.base.nominal.grid.bs_pu[1] == pytest.approx(0.05)
    discrete = read_raw33_shunts(raw, mode="steps")
    values = [-10 * i + 7 * j for i in range(3) for j in range(4)]
    bank = discrete.devices[0]
    for target in np.linspace(-28, 28, 101):
        position = bank.project(target, "steps")
        assert abs(bank.decode(position, "steps") - target) == pytest.approx(
            min(abs(v - target) for v in values)
        )
    settings = {"27": [1, 2]}
    study = discrete.at(settings)
    settings["27"][0] = 2
    assert study.nominal.assumptions["raw_shunt_settings"] == {"27": [1, 2]}
    for bad in [None, {}, {"28": [1, 1]}, {"27": [2, 4]}, {"27": [-1, 2]}, {"27": [2, 3, 1]}]:
        with pytest.raises(ValueError):
            discrete.at(bad)
    with pytest.raises(ValueError, match="block"):
        read_raw33_shunts(raw.replace(b"5,2,-10", b"5,1.5,-10"), mode="steps")
    offline = raw.replace(b"27,2,0,1,", b"27,2,0,0,")
    no_banks = read_raw33_shunts(offline, mode="steps")
    assert no_banks.devices == () and no_banks.initial().nominal.grid.bs_pu[1] == 0.0


def test_step_projection_handles_extreme_ratios_and_terminating_blocks():
    from native_grid import read_raw33_shunts

    def raw(blocks):
        return case(**{"SWITCHED SHUNT": "27,1,0,1,1.1,.9,0,100,'',15," + blocks})

    scheduled = read_raw33_shunts(raw("10,10,5000,1e-308"), mode="steps")
    values = scheduled.initial().nominal.assumptions["raw_shunt_settings"]["27"]
    assert values[0] in (1, 2) and 0 <= values[1] <= 5000 and all(type(q) is int for q in values)
    for blocks in ("0,5,4,50", "1,0,4,50"):
        empty = read_raw33_shunts(raw(blocks), mode="steps")
        assert empty.initial().nominal.assumptions["raw_shunt_settings"] == {"27": []}
        assert empty.initial().nominal.grid.bs_pu[1] == pytest.approx(0.0)
    for bad in ("-2,0", "1.5,0", "1,1e308,1,1e308"):
        with pytest.raises(ValueError):
            read_raw33_shunts(raw(bad), mode="steps")


@pytest.mark.parametrize("mode", ["continuous", "steps"])
def test_nonfinite_shunt_range_or_units_fail_before_dispatch(mode, tmp_path, capsys):
    from native_grid import read_raw33_shunts

    huge = case(**{"SWITCHED SHUNT": "27,1,0,1,1.1,.9,0,100,'',0,1,1e308"})
    path = tmp_path / "invalid.raw"
    for payload in [
        huge.replace(b"'',0,1,1e308", b"'',-1e308,1,1e308"),
        huge.replace(b"0, 100, 33", b"0, 0.5, 33"),
        huge.replace(b"'Remote',230", b"'Remote',0.5"),
        huge.replace(b"'Remote',230", b"'Remote',1e-199"),
    ]:
        with pytest.raises(ValueError):
            read_raw33_shunts(payload, mode=mode)
        path.write_bytes(payload)
        assert main(["--formulation", "raw33", "--raw-shunts", mode, "--validate-only", str(path)]) == 1
        assert json.loads(capsys.readouterr().out)["stage"] == "error"


@pytest.mark.parametrize("recover", [True, False])
def test_source_norm_retry_is_required_and_fails_closed(monkeypatch, recover):
    from dataclasses import replace
    from native_grid.api import OpfSolver, audit_ac_opf

    c = read_raw33(case()).nominal
    good = c.solve(tol=1.0e-8)
    assert good["ok"]
    p = good["point"]
    perturbed = replace(p, x=p.x.copy())
    # Both component errors fall below 1e-7 pu while the complex
    # magnitude exceeds it. All data still undergo the native audit.
    perturbed.x[4] += 7.8e-8
    perturbed.x[6] += 7.8e-8
    audit = audit_ac_opf(c.grid, perturbed, c.demand, c.bounds, terminal_limits=c.terminal_limits)
    assert audit["ok"]
    first = dict(good, point=perturbed, audit=audit)
    accepted, physical = c.checked_output(perturbed, audit, tol=1.0e-7)
    assert not accepted and physical["max_mismatch_mva"] > 1.0e-5
    later = good if recover else dict(good, ok=False, point=None, iters=-1)
    results = iter([first, later])
    monkeypatch.setattr(OpfSolver, "solve", lambda *a, **kw: next(results))
    result = c.solve(tol=1.0e-7)
    assert bool(result["ok"]) is recover
    if recover:
        assert result["refinement"] == "source balance"
        assert result["iters"] == first["iters"] + later["iters"]
        assert result["output"]["max_mismatch_mva"] <= 1.0e-5
    else:
        assert result["output"]["max_mismatch_mva"] > 1.0e-5
