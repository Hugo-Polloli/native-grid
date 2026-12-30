"""Check an installed wheel, replay a dispatch and reject a damaged export."""

import argparse
import base64
import csv
import hashlib
import importlib.metadata as md
import importlib.util
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from pathlib import Path

from native_grid import ffi

root = Path(__file__).resolve().parents[1]
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
parser = argparse.ArgumentParser()
parser.add_argument("wheel", type=Path)
parser.add_argument("pglib", type=Path)
parser.add_argument("--continuous", type=Path)
parser.add_argument("--steps", type=Path)
parser.add_argument("--iidm", type=Path, nargs="+")
args = parser.parse_args()
wheel = args.wheel
mode = "iidm" if args.iidm else "bare"
assert sys.flags.isolated and "PYTHONPATH" not in os.environ and "NATIVE_GRID_LIB" not in os.environ
assert not any(p and Path(p).resolve().is_relative_to(root) for p in sys.path)

lib = ffi.find_library_path()
assert (
    lib.parent == Path(ffi.__file__).parent
    and lib.parent == Path(md.distribution("native-grid").locate_file("native_grid")).resolve()
    and lib.parent.parent.name == "site-packages"
    and not lib.is_relative_to(root)
)
cli = Path(sysconfig.get_path("scripts")) / ("native-grid.exe" if os.name == "nt" else "native-grid")
assert cli.resolve() == Path(shutil.which("native-grid")).resolve()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(p):
    return sha(Path(p).read_bytes())


data = {
    "wheel": wheel.name,
    "license": md.metadata("native-grid")["License-Expression"],
    "wheel_sha256": digest(wheel),
    "binary_sha256": digest(lib),
    "abi": ffi.get_library().ng_abi_version(),
    "features": ffi.get_library().ng_abi_features(),
    "version": md.version("native-grid"),
    "numpy": md.version("numpy"),
    "python": platform.python_version(),
    "mode": mode,
}
assert data["license"] == "PolyForm-Noncommercial-1.0.0"
assert (
    data["abi"] == 3
    and data["features"] & ffi.NG_FEAT_AC_PI_REFINEMENT
    and data["features"] & ffi.NG_FEAT_TERMINAL_LIMITS
)
assert (mode == "iidm") == bool(importlib.util.find_spec("pypowsybl"))
if mode != "iidm":
    for mod in ("pandas", "scipy", "highspy"):
        assert not importlib.util.find_spec(mod)
with zipfile.ZipFile(wheel) as z:
    assert len(z.namelist()) == len(set(z.namelist()))
    (record,) = [name for name in z.namelist() if name.endswith(".dist-info/RECORD")]
    records = list(csv.reader(io.StringIO(z.read(record).decode())))
    assert len(records) == len(z.namelist()) and {name for name, *_ in records} == set(z.namelist())
    for name, h, n in records:
        raw = z.read(name)
        if name == record:
            assert not h and not n
            continue
        assert h == "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip(
            "="
        ) and int(n) == len(raw), name
    (license_file,) = [n for n in z.namelist() if n.endswith(".dist-info/licenses/LICENSE")]
    assert z.read(license_file) == (root / "LICENSE").read_bytes()
    src = root / "python/native_grid"
    assert set("native_grid/" + p.name for p in src.glob("*.py")) | {"native_grid/" + lib.name} == {
        n for n in z.namelist() if n.startswith("native_grid/")
    }
    for p in src.glob("*.py"):
        assert p.read_bytes() == z.read("native_grid/" + p.name) == (lib.parent / p.name).read_bytes(), p
    assert z.read("native_grid/" + lib.name) == lib.read_bytes()
    data.update(record_count=len(records), package_modules=len(list(src.glob("*.py"))))
suites = [("pglib", args.pglib, "--kkt-tol 1e-9")]
for setting in ("continuous", "steps"):
    path = getattr(args, setting)
    if path:
        suites.append(("raw33", path, f"--raw-go-ratings --raw-shunts {setting}"))
if args.iidm:
    data["pypowsybl"] = md.version("pypowsybl")
    opts = "--component 0 --voltage-band-pu 0.8 1.2 --reactive-band-mvar -5000 5000 --hvdc-setpoints --fix-unbounded-generators --terminal-limits"
    suites = [("iidm", path, opts) for path in args.iidm]
data["results"] = []
with tempfile.TemporaryDirectory() as d:

    def invoke(cmd, rc=0):
        result = subprocess.run([cli, *cmd], cwd=d, capture_output=True)
        if result.returncode != rc:
            raise RuntimeError((cmd, result.stdout[-900:], result.stderr[-500:]))
        return json.loads(result.stdout)

    for i, (form, p, opts) in enumerate(suites):
        path = p.resolve()
        s = Path(d) / f"solution{i}.json"
        cli_args = [str(path), "--formulation", form, *opts.split()]
        a = invoke([*cli_args, "--solution", s])
        assert a["ok"] and a["stage"] == "solved" and a["input_sha256"] == digest(path)
        b = invoke([*cli_args, "--verify-solution", s])
        assert b["ok"] and b["stage"] == "verified" and b["solution_sha256"] == digest(s)
        assert b["input_sha256"] == a["input_sha256"] and abs(b["kkt"] - a["kkt"]) <= 1e-12
        altered = json.loads(s.read_bytes())
        altered["point"]["x"][0] += 0.5
        damaged = Path(d) / f"tamper{i}.json"
        damaged.write_text(json.dumps(altered), encoding="utf-8")
        bad = invoke([*cli_args, "--verify-solution", damaged], 1)
        assert not bad["ok"] and bad["stage"] == "error"
        rec = {
            k: b[k]
            for k in (
                "input_sha256",
                "solution_sha256",
                "kkt",
                "formulation",
                "buses",
                "max_mismatch_mva",
                "stage",
            )
        }
        rec.update(name=path.name, rejected_tamper=bad["error"][:160])

        data["results"].append(rec)
print(json.dumps(data, indent=2, allow_nan=False))
