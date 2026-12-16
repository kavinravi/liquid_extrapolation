"""Re-express every possible measurement at the same virtual timestamp."""

import argparse
import csv
import json
import lzma
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts.spin_export import HEADER, choices
from study.run import file_hash

METHODS = ("first", "middle", "last", "average", "wrong")


def transform(x, a, reverse=False):
    """In canonical coordinates move the query by the same angle as the observed line."""
    v = x.reshape(360, 2, 2, 3)[..., a]
    shift = (1 if reverse else -1) * 60 * (a - np.arange(3))
    return np.stack([np.roll(v, d, axis=0) for d in shift], axis=-1).reshape(x.shape)


def variants(g, c):
    require(
        np.isfinite(c).all() and np.isfinite(g).all() and (g >= 0).all(),
        "Invalid forecast",
    )
    scores = []
    for a in range(3):
        gain, d = transform(g, a), transform(c, a)
        yield gain, d
        scores.append(np.sign(d) * np.sqrt(gain))
    avg = np.mean(scores, axis=0)
    yield np.abs(avg), avg
    yield transform(g, 0, True), transform(c, 0, True)


def export(root, original):
    with lzma.open(original, "rt", newline="") as stream:
        table = csv.reader(stream)
        require(next(table) == HEADER, "Wrong policy header")
        yield [*HEADER[:3], "variant", *HEADER[3:]]
        for letter in "ab":
            folder = root / ("sector_" + letter)
            record = json.loads((folder / "receipt.json").read_text())
            scores = folder / "scores.csv"
            require(file_hash(scores) == record["scores"], "Unexpected score export")
            with scores.open() as f:
                rows = csv.DictReader(f)
                for info in record["runs"]:
                    s, net = info["seed"], info["model"]
                    path = folder / "raw" / f"{s}_{net}.npz"
                    require(
                        path.parent == folder / "raw"
                        and file_hash(path) == info["sha256"],
                        "Changed transfer",
                    )
                    with np.load(path, allow_pickle=False) as data:
                        for _ in range(2 if s else 224):
                            r = next(rows)
                            seed, model, grid = r["case_seed"], r["control"], r["grid"]
                            key = [seed, net if s else model, grid]
                            require(
                                int(r["seed"]) == s and r["model"] == net,
                                "Wrong record",
                            )
                            p = f"{seed}_{model}_{grid}_"
                            g, c, idx = (
                                data[p + v] for v in ("gain", "coefficient", "index")
                            )
                            require(
                                next(table) == key + choices(g, c, idx),
                                "Original choices differ",
                            )
                            for variant, (a, b) in zip(
                                METHODS, variants(g, c), strict=True
                            ):
                                yield [*key, variant, *choices(a, b, a.argmax(-1))]
                require(next(rows, None) is None, "Extra records")
        require(next(table, None) is None, "Extra choices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "original", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    policy = export(args.root, args.original)
    if args.record:
        with lzma.open(args.output, "xt", newline="", preset=4) as stream:
            csv.writer(stream).writerows(policy)
    else:
        with lzma.open(args.output, "rt", newline="") as stream:
            for n, (p, q) in enumerate(zip(policy, csv.reader(stream), strict=True)):
                require(p == q, "Changed decision")
        require(n == 12480, "Missing policy tables")
    print("Verified export", file_hash(args.output))


if __name__ == "__main__":
    main()
