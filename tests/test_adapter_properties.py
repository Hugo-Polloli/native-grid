"""Small seeded adapter probes. Check original units as well as native KKT."""

from dataclasses import replace
from random import Random

import numpy as np
import pytest

from native_grid import audit_ac_opf, read_matpower, read_raw33
from native_grid.iidm import read_iidm
from test_matpower import DATA
from test_raw33 import TX, case as raw_case


def audited(case):
    solved = case.solve(tol=1e-7)
    assert solved["ok"], solved.get("audit")
    point = solved["point"]
    options = dict(terminal_limits=getattr(case, "terminal_limits", None), tol=1e-7)

    def verify(p):
        return audit_ac_opf(case.grid, p, case.demand, case.bounds, **options)

    assert verify(point)["ok"]
    # A stationary result must fail after a pure price or injection perturbation.
    for field in ("lam_g", "x"):
        data = getattr(point, field).copy()
        data[0] += 0.02
        assert not verify(replace(point, **{field: data}))["ok"]
    return solved["output"]


@pytest.mark.parametrize("seed", range(8))
def test_matpower_antiparallel(seed):
    rng = Random(seed)
    mw = rng.uniform(38, 55)
    x = rng.uniform(0.06, 0.15)
    rate = 0 if seed % 2 else 120
    data = DATA.replace(b"45, 9", f"{mw}, 9".encode()).replace(
        b"90 7 0 0 0 0 0 0 0 0 0 0 0", f"90 7 .003 {x} 0 {rate} 0 0 0 0 1 -40 40".encode()
    )
    case = read_matpower(data)
    np.testing.assert_array_equal(case.grid.has_rate_mask, [True, bool(rate)])
    out = audited(case)
    v = out["bus"][:, 7] * np.exp(1j * np.deg2rad(out["bus"][:, 8]))
    i = (v[0] - v[2]) / complex(0.003, x)
    expected = 50 * np.array([v[0], -v[2]]) * i.conjugate()
    np.testing.assert_allclose(out["branch"][2, 13:17], expected.view(float), atol=1e-8)
    assert out["gen"][1, 1] - out["branch"][0, 15] - expected[0].real == pytest.approx(mw, abs=1e-5)


@pytest.mark.parametrize("seed", range(8))
def test_raw_winding_bases_and_signed_impedance(seed):
    rng = Random(seed)
    cz = 1 + seed % 2
    winding = rng.choice([66, 115, 138])
    resistance = (-1 if seed & 2 else 1) * rng.uniform(0.0001, 0.002)
    tx = (
        TX.replace("'X',1,1,1,0.01", f"'X',1,{cz},1,0.01")
        .replace("0.01,0.08,100", f"{resistance},0.08,80")
        .replace("1,115", f"1,{winding}")
    )
    if seed & 4:
        # A two-winding mismatch counts once. Cover a primary-only mismatch too.
        tx = tx.replace("5,120,150", "5,0,150").replace("1.03,230", "1.03,220")
        if seed & 2:
            tx = tx.replace(f"1,{winding}", "1,230")
            winding = 230
    raw = raw_case(**{"BRANCH": "", "TRANSFORMER": tx, "IMPEDANCE CORRECTION": "9,-10,1,10,1"})
    with pytest.raises(ValueError, match=f"CZ={cz}"):
        read_raw33(raw)
    if cz == 2:
        with pytest.raises(ValueError, match="CZ=2"):
            read_raw33(raw, go_ratings=True)
    matched = raw.replace(b"'Remote',230", f"'Remote',{winding}".encode())
    matched = matched.replace(b"1.03,220", b"1.03,230")
    case = read_raw33(raw if cz == 1 else matched, go_ratings=True).nominal
    assert case.assumptions["cz1_nomv_mismatches"] == int(cz == 1)
    assert np.isinf(case.current_limit_a).all()
    assert np.isinf(case.apparent_limit_mva).all() == bool(seed & 4)
    out = audited(case)
    left, right = out["voltage_kv"] / [230, 230 if cz == 1 else winding]
    primary = left / (1.03 * np.exp(1j * np.deg2rad(5)))
    current = (primary - right) / (complex(resistance, 0.08) * (1 if cz == 1 else 1.25))
    expected = 100 * np.array(
        [primary * current.conjugate() + abs(left) ** 2 * (0.01 + 0.02j), -right * current.conjugate()]
    )
    np.testing.assert_allclose(out["branch_mva"][0], expected, atol=1e-8)


@pytest.mark.parametrize("seed", range(4))
def test_iidm_unrated_signed_transformer(seed):
    pp = pytest.importorskip("pypowsybl")
    network = pp.network.create_ieee14()
    transformer = network.get_2_windings_transformers().index[seed % 3]
    rng = Random(seed)
    r = (-1 if seed % 2 else 1) * rng.uniform(0.0001, 0.001)
    network.update_2_windings_transformers(id=transformer, r=r)
    load = network.get_loads().iloc[0]
    change = rng.uniform(-1, 1)
    network.update_loads(id=load.name, p0=load.p0 + change)
    case = read_iidm(
        network, voltage_band_pu=(0.8, 1.2), reactive_band_mvar=(-5000, 5000), terminal_limits=True
    )
    assert case.demand[:14].sum() * 100 == pytest.approx(259 + change)
    assert not case.terminal_limits.any()
    out = audited(case)
    t = network.get_2_windings_transformers(all_attributes=True).loc[transformer]
    volts = dict(zip(case.bus_ids, out["voltage_kv"]))
    left = volts[t.bus1_id] * t.rho * np.exp(1j * np.deg2rad(t.alpha))
    right = volts[t.bus2_id]
    current = (left - right) / complex(r, t.x_at_current_tap)
    shunt = complex(t.g_at_current_tap, t.b_at_current_tap)
    expected = [left * (current + left * shunt).conjugate(), -right * current.conjugate()]
    idx = case.branches.ids.tolist().index(transformer)
    np.testing.assert_allclose(out["branch_mva"][idx], expected, atol=1e-8)
