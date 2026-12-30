"""Fetch only the four public PGLib-OPF v23.07 inputs for the integration tests."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

SOURCE = "https://raw.githubusercontent.com/power-grid-lib/pglib-opf/dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3"
CASES = {
    "pglib_opf_case14_ieee.m": "bd5c568621de65e4b0922317010868bc7fa94173807faa10ea8fdbbe77c28106",
    "pglib_opf_case118_ieee.m": "b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78",
    "pglib_opf_case300_ieee.m": "7ecf056d5942135765200ad7ae8791c28f0d35fb1dc888ba2c32dfc950f3c2f5",
    "pglib_opf_case1888_rte.m": "f4bc237298ed7c2e9291070f3c3a0983319565c12b801114a1e29641d0b5bff0"
}


def main():
    directory = Path(__file__).resolve().parents[1] / "cases"
    directory.mkdir(exist_ok=True)
    for name, digest in CASES.items():
        path = directory / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(f"{SOURCE}/{name}", timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected PGLib input: {name}")
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)


if __name__ == "__main__":
    main()
