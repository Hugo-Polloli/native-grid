"""Compare header and GO interpretations in two decoders on each RAW input."""

import argparse
import json
from pathlib import Path

from native_grid import read_raw33
from profile33 import parse, sha


def check(path):
    digest = sha(path)
    go = parse(path, go_ratings=True)
    study = read_raw33(path, go_ratings=True).nominal
    count = go["cz1_nomv_mismatches"]
    if count != study.assumptions["cz1_nomv_mismatches"]:
        raise ValueError(f"{path}: inconsistent active transformer counts")
    rejected = []
    for reader in (parse, read_raw33):
        try:
            reader(path)
        except ValueError as exc:
            if "CZ=1" not in str(exc):
                raise
            rejected.append(reader.__name__)
    # Strict validation also covers offline windings. Only active ones enter the GO count.
    if len(rejected) == 1 or (count and not rejected) or sha(path) != digest:
        raise ValueError(f"{path}: inconsistent strict interpretation or changed input")
    return dict(
        case=path.name, input_sha256=digest, strict_rejected=bool(rejected), go_active_mismatches=count
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    for path in parser.parse_args().cases:
        print(json.dumps(check(path)), flush=True)


if __name__ == "__main__":
    main()
