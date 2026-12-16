"""Aggregate error over all queried rows, retaining the original first-attempt gates."""

import csv
import json
from itertools import product
from math import sqrt
from statistics import fmean

from harness.storage import require
from mixing import AMPLITUDES, LENGTHS
from scripts import mixing_precision as study
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from study.run import file_hash


def read():
    data = {}
    for w in range(2):
        path = OUT / study.NAME / f"worker_{w}"
        meta = json.loads((path / "manifest.json").read_text())
        scores = path / "scores.csv"
        require(meta["files"]["scores.csv"] == file_hash(scores), "Scores changed")
        with scores.open() as f:
            for row in csv.DictReader(f):
                k = row["panel"], int(row["bits"]), int(row["length"]), int(row["seed"])
                require(
                    k not in data and int(row["n"]) == 256 and (k[3] - 59101) % 2 == w,
                    "Wrong group",
                )
                data[k] = row
    require(
        set(data) == set(product(AMPLITUDES, (32, 64), LENGTHS.values(), range(59101, 59133))),
        "Missing diagnostics",
    )
    return data


def aggregate(data):
    out = []
    for amp, b, n in product(AMPLITUDES, (32, 64), LENGTHS.values()):
        source = [data[amp, b, n, i] for i in range(59101, 59133)]
        for subset in ("all", "accepted", "failed"):
            block = [
                r
                for r in source
                if subset == "all" or (r["original_failure"] == "True") == (subset == "failed")
            ]
            if not block:
                continue
            sums = {
                k: sum(int(r[k]) for r in block)
                for k in ("n", "shape_fail", "both", "large", "state_drift", "first_step")
            }
            values = {
                k: sqrt(fmean(float(r[k]) ** 2 for r in block))
                for k in (
                    "difference",
                    "rmse",
                    "solo_rmse",
                    "ref_rmse",
                    "batch_vs_ref",
                    "solo_vs_ref",
                )
            }
            out.append(
                dict(
                    panel=amp,
                    subset=subset,
                    bits=b,
                    length=n,
                    systems=len(block),
                    with_both=sum(int(r["both"]) > 0 for r in block),
                    maximum=max(float(r["maximum"]) for r in block),
                    checked_max=max(float(r["checked_max"]) for r in block),
                    **sums,
                    **values,
                )
            )
    return out


if __name__ == "__main__":
    table = aggregate(read())
    require(len(table) == 90, "Missing precision groups")
    write_csv(OUT / study.NAME / "means.csv", table)
    print(len(table))
