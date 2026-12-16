"""Compare shared and independent averaging, with one vote per system draw."""

import csv
import json
import math
from collections import defaultdict
from itertools import product
from statistics import fmean

from harness.storage import require
from scripts import endpoint_noisy as pilot
from scripts.compare import holm, write_csv
from scripts.endpoint_noise_run import NAME, OUT, SEEDS
from scripts.orbit_contrasts import statistics
from study.run import file_hash

ROOT = OUT / NAME
PAIRS = (
    ("half", "split"),
    ("shared", "ode"),
    ("shared", "drift"),
    ("shared", "fixed"),
    ("shared", "narrow"),
)
SIZES = tuple(2**j for j in pilot.POWER)
SETTINGS = tuple(product(SIZES, pilot.NOISE))


def read(seed):
    folder = ROOT / str(seed)
    m = json.loads((folder / "manifest.json").read_text())
    p = folder / "scores.csv"
    require(m["seed"] == seed and file_hash(p) == m["files"]["scores.csv"], "Bad seed archive")
    with p.open() as f:
        seen = set()
        for row in csv.DictReader(f):
            field, n, s, q, method = (
                row["field"],
                int(row["n"]),
                float(row["noise"]),
                int(row["q"]),
                row["method"],
            )
            key = (field, n, s, q, method)
            t = float(row["t"])
            query = (*pilot.QUERIES, n ** (-1 / 7))
            mse, clip, vel, err = (
                float(row[a]) for a in ("mse", "clipped", "velocity_mse", "solver_delta")
            )
            require(
                int(row["seed"]) == seed
                and key not in seen
                and 0 <= q < len(query)
                and query[q] == t
                and 0 < mse < math.inf
                and 0 <= clip <= 1
                and 0 <= vel < math.inf
                and 0 <= err < math.inf,
                "Invalid result",
            )
            seen.add(key)
            yield key, (mse, clip, vel, err, int(row["cutoff"]), t)
        require(
            seen == set(product(pilot.FIELDS, SIZES, pilot.NOISE, range(7), pilot.METHODS)),
            "Wrong panel inventory",
        )


def direction(r):
    if r["p_holm"] <= 0.05:
        if r["wins"] > r["n"] / 2 and r["low"] > 0 and r["benefit"] >= math.log(1.10):
            return 1
        if (
            r["n"] - r["wins"] - r["ties"] > r["n"] / 2
            and r["high"] < 0
            and r["benefit"] <= -math.log(1.10)
        ):
            return -1
    return 0


def contrast(data, seeds):
    draws, tests = [], []
    for f, q, (m, c) in product(pilot.FIELDS, (0, 5), PAIRS):
        cfg = dict(field=f, q=q, t=pilot.QUERIES[q], method=m, control=c)
        changes = []
        for seed in seeds:
            value = fmean(
                math.log(data[f, n, s, q, c][seed][0] / data[f, n, s, q, m][seed][0])
                for n, s in SETTINGS
            )
            draws.append(cfg | dict(seed=seed, log_ratio=value, ratio=math.exp(value)))
            changes.append(value)
        stats = statistics(changes, len(seeds))
        tests.append(
            cfg
            | stats
            | dict(
                ratio=math.exp(stats["benefit"]),
                ratio_low=math.exp(stats["low"]),
                ratio_high=math.exp(stats["high"]),
            )
        )
    require(len(tests) == 30 and len(draws) == 30 * len(seeds), "Wrong contrasts")
    holm(tests)
    for r in tests:
        r["direction"] = direction(r)
    return tests, draws


def run():
    data = defaultdict(dict)
    for seed in SEEDS:
        for k, row in read(seed):
            data[k][seed] = row
    means = []
    for (f, n, s, q, m), by_seed in data.items():
        require(len(by_seed) == len(SEEDS), "Missing draws")
        mse, clip, vel, err, bw, t = zip(*by_seed.values(), strict=True)
        require(len(set(bw)) == len(set(t)) == 1, "Configuration changed")
        means.append(
            dict(
                field=f,
                n=n,
                noise=s,
                q=q,
                t=t[0],
                method=m,
                cutoff=bw[0],
                mse=fmean(mse),
                maximum=max(mse),
                clipped=fmean(clip),
                velocity_mse=fmean(vel),
                solver_max=max(err),
            )
        )
    tests, draws = contrast(data, SEEDS)
    write_csv(ROOT / "means.csv", means)
    write_csv(ROOT / "contrasts.csv", tests)
    write_csv(ROOT / "paired.csv", draws)
    print(len(means), len(tests), len(draws), sum(bool(r["direction"]) for r in tests))


if __name__ == "__main__":
    run()
