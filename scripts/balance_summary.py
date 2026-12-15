"""Count unusable path banks before and after finite-horizon balanced reduction."""

import csv
import json
import math
from collections import defaultdict
from statistics import median

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from study.run import file_hash


def run():
    folder = OUT / "balancing"
    source = folder / "scores.csv"
    if (
        file_hash(source)
        != json.loads((folder / "manifest.json").read_text())["files"][source.name]
    ):
        raise ValueError("Changed score table")
    groups = defaultdict(list)
    with source.open() as f:
        for r in csv.DictReader(f):
            e = float(r["rmse"] or "inf")
            if (r["finite"] == "True") != math.isfinite(e) or (r["unusable"] == "True") != (
                e > 10 * float(r["zero"])
            ):
                raise ValueError("Invalid failure flag")
            for arm in ("all", r["source"]):
                groups[arm, r["method"], r["shift"]].append((e, r))
    assert len(groups) == 210
    rows = []
    for (arm, method, shift), group in groups.items():
        n = 144 if arm == "all" else 36
        assert len(group) == len({(r["task"], r["seed"], r["source"]) for _, r in group}) == n
        rows.append(
            dict(
                source=arm,
                method=method,
                shift=shift,
                n=n,
                median=median(e for e, _ in group),
                nonfinite=sum(not math.isfinite(e) for e, _ in group),
                unusable=sum(r["unusable"] == "True" for _, r in group),
                kept_two=sum(int(r["rank"]) == 2 for _, r in group),
            )
        )
    write_csv(folder / "summary.csv", rows)


if __name__ == "__main__":
    run()
