"""Recover the exact timestamp and decoder from each verified, frozen response map."""

import argparse
import csv
import json
import lzma
from pathlib import Path

import numpy as np

from harness.storage import require
from study.run import file_hash

# Each digit is 3 * timestamp index + 2 + sign. Keep the timestamp even for a coin.
MASKS = ((0, 1, 2), (1, 2), (0, 2), (0, 1))
HEADER = ["seed", "model", "panel", "three", "omit_first", "omit_second", "omit_last"]


def choices(gain, coefficient, full):
    require(
        gain.shape == coefficient.shape == (720, 2, 3)
        and np.isfinite(gain).all()
        and np.isfinite(coefficient).all(),
        "Bad sampling map",
    )
    result = []
    for mask in MASKS:
        index = np.take(mask, gain[..., mask].argmax(-1))
        if len(mask) == 3:
            np.testing.assert_array_equal(index, full)
        score = np.take_along_axis(coefficient, index[..., None], -1)[..., 0]
        code = 3 * index + np.sign(score).astype(int) + 2
        result.append((code + 48).astype("u1").tobytes().decode("ascii"))
    return result


def export(root):
    yield HEADER
    for letter in "ab":
        folder = root / ("sector_" + letter)
        receipt = json.loads((folder / "receipt.json").read_text())
        scores = folder / "scores.csv"
        require(
            file_hash(scores) == receipt["scores"] and len(receipt["runs"]) == 513,
            "Changed source",
        )
        with scores.open() as stream:
            rows = {}
            for row in csv.DictReader(stream):
                rows.setdefault((int(row["seed"]), row["model"]), []).append(row)
        for info in receipt["runs"]:
            key = seed, name = info["seed"], info["model"]
            path = folder / "raw" / f"{seed}_{name}.npz"
            require(
                path.parent == folder / "raw" and file_hash(path) == info["sha256"],
                "Changed table",
            )
            with np.load(path, allow_pickle=False) as bank:
                for r in rows.pop(key):
                    s, m, g = int(r["case_seed"]), r["control"], r["grid"]
                    prefix = f"{s}_{m}_{g}_"
                    yield [
                        str(s),
                        name if seed else m,
                        g,
                        *choices(
                            *(
                                bank[prefix + k]
                                for k in ("gain", "coefficient", "index")
                            )
                        ),
                    ]
        require(not rows, "Unmatched tables")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    policy = list(export(args.root))
    require(len(policy) == 1 + 39 * 32 * 2, "Wrong number of policies")
    if args.record:
        with lzma.open(args.output, "xt", newline="", preset=4) as stream:
            csv.writer(stream).writerows(policy)
    with lzma.open(args.output, "rt", newline="") as stream:
        require(list(csv.reader(stream)) == policy, "Changed decisions")
    print(len(policy) - 1, "policy tables", file_hash(args.output))


if __name__ == "__main__":
    main()
