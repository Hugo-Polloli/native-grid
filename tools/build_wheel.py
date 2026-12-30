# /// script
# requires-python = ">=3.11"
# dependencies = ["setuptools>=77", "wheel>=0.45"]
# ///
# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Build a local platform wheel containing a generic-CPU Rust cdylib."""

import argparse
from contextlib import chdir
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig
from tempfile import TemporaryDirectory
import tomllib
import zipfile

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel


ROOT = Path(__file__).resolve().parents[1]
# The Python wrapper uses ctypes. No CPython extension ABI or Python headers.
TARGETS = {
    "win-amd64": ("x86_64-pc-windows-msvc", "native_grid.dll"),
    "linux-x86_64": ("x86_64-unknown-linux-gnu", "libnative_grid.so"),
}


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


class CtypesWheel(bdist_wheel):
    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


def build(output: Path, *, features: tuple[str, ...] = ()) -> Path:
    host = sysconfig.get_platform()
    if host not in TARGETS:
        raise RuntimeError(f"unconfigured platform {host}, build the Rust library from source")
    target, library = TARGETS[host]
    output = output.resolve()
    platform = host.replace("-", "_")
    tag = f"py3-none-{platform}"
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    expected = output / f"native_grid-{project['version']}-{tag}.whl"
    if expected.exists():
        raise FileExistsError(expected)
    with TemporaryDirectory(prefix="native-grid-wheel-") as scratch:
        root = Path(scratch)
        # Keep wheel and local development objects separate. The checkout
        # defaults to target-cpu=native, which is unsafe for a binary wheel.
        env = os.environ.copy()
        env.pop("RUSTFLAGS", None)
        env["CARGO_ENCODED_RUSTFLAGS"] = "-C\x1ftarget-cpu=generic"
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "-j",
                "2",
                "-p",
                "native-grid-ffi",
                *(["--features", ",".join(features)] if features else []),
                "--target",
                target,
                "--target-dir",
                str(root / "objects"),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        binary = root / "objects" / target / "release" / library
        src = root / "package"
        pkg = src / "python/native_grid"
        pkg.mkdir(parents=True)
        shutil.copyfile(ROOT / "pyproject.toml", src / "pyproject.toml")
        shutil.copyfile(ROOT / "LICENSE", src / "LICENSE")
        modules = {p.name: p.read_bytes() for p in (ROOT / "python/native_grid").glob("*.py")}
        for name, content in modules.items():
            (pkg / name).write_bytes(content)
        shutil.copyfile(binary, pkg / library)
        wheels = root / "wheels"
        with chdir(src):
            setup(
                script_name="build_wheel.py",
                script_args=["bdist_wheel", "--dist-dir", str(wheels)],
                distclass=BinaryDistribution,
                cmdclass={"bdist_wheel": CtypesWheel},
                package_data={"native_grid": [library]},
            )
        (wheel,) = wheels.glob("*.whl")
        with zipfile.ZipFile(wheel) as z:
            (meta,) = (n for n in z.namelist() if n.endswith(".dist-info/WHEEL"))
            lines = z.read(meta).decode().splitlines()
            (license_file,) = (n for n in z.namelist() if n.endswith(".dist-info/licenses/LICENSE"))
            packaged = {Path(n).name: z.read(n) for n in z.namelist() if n.endswith(".py")}
            if (
                packaged != modules
                or z.read(license_file) != (ROOT / "LICENSE").read_bytes()
                or wheel.name != expected.name
                or "Root-Is-Purelib: false" not in lines
                or f"Tag: {tag}" not in lines
                or z.read("native_grid/" + library) != binary.read_bytes()
            ):
                raise RuntimeError("wheel contents or platform mismatch")
        output.mkdir(parents=True, exist_ok=True)
        path = output / wheel.name
        with path.open("xb") as f:
            f.write(wheel.read_bytes())
        return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--feature", action="append", default=[],
                        choices=["native-lu", "native-hsl"],
                        help="include an optional solver feature, repeat for both")
    args = parser.parse_args()
    built = build(args.out_dir, features=tuple(args.feature))
    print(built, hashlib.sha256(built.read_bytes()).hexdigest())
