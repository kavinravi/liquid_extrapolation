"""Paired seed bootstrap of median forecast horizons. A wholly censored curve has no slope."""

import csv
import json
import math
from collections import defaultdict

import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.phase_precision import N, SIGMA, METHODS
from scripts.sweep_summary import OUT
from study.run import file_hash

DATA = OUT / "phase_precision"


def summarize(a, draws):
    require(a.shape[1] == len(N) and np.all(a > 0), "Bad horizons")
    if np.isinf(a).all():
        return None, {}
    require(np.isfinite(a).all(), "Handle partial censoring explicitly")
    med = np.median(a, 0)
    resampled = np.median(a[draws], axis=1)
    log = np.log(N)
    center = log - log.mean()
    direction = center / (center @ center)
    slope = np.log(med) @ direction
    lo, hi = np.quantile(np.log(resampled) @ direction, [0.025, 0.975])
    return (med, *np.quantile(resampled, [0.025, 0.975], axis=0)), dict(
        slope=slope, low=lo, high=hi
    )


def run():
    scores = DATA / "scores.csv"
    require(
        file_hash(scores) == json.loads((DATA / "manifest.json").read_text())["files"][scores.name],
        "Damaged grid",
    )
    groups = defaultdict(dict)
    with scores.open() as stream:
        for row in csv.DictReader(stream):
            table = groups[row["law"], row["method"], float(row["sigma"])]
            key = int(row["seed"]), int(row["n"])
            require(
                key not in table and (row["censored"] == "True") == (row["horizon"] == ""),
                "Bad row",
            )
            table[key] = float(row["horizon"] or math.inf)
    draws = np.random.default_rng(981712).integers(32, size=(4096, 32))
    slopes, summary = [], []
    for (law, method, sigma), table in groups.items():
        require(len(table) == len(N) * 32, "Incomplete horizon curve")
        a = np.array([[table[i, n] for n in N] for i in range(15401, 15433)])
        intervals, values = summarize(a, draws)
        tags = dict(law=law, method=method, sigma=sigma)
        slopes.append(dict(**tags, censored=intervals is None, **values))
        for i, n in enumerate(N):
            entry = (
                dict(zip(("median", "low", "high"), (v[i] for v in intervals), strict=True))
                if intervals
                else {}
            )
            summary.append(dict(**tags, n=n, censored=intervals is None, **entry))
    require(len(slopes) == len(SIGMA) * (5 * len(METHODS) + 1), "Missing curves")
    write_csv(DATA / "horizons.csv", summary)
    write_csv(DATA / "slopes.csv", slopes)
    print(
        len(summary),
        "medians,",
        len(slopes),
        "slopes including",
        sum(r["censored"] for r in slopes),
        "censored",
    )


if __name__ == "__main__":
    run()
