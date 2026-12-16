"""Finite Bayes risks after one, two or many hidden independent Gaussian displacements."""

import argparse
import csv
import json
from math import asin, log, pi, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.special import ndtr

from harness.storage import require
from scripts import mixing_paths as paths
from scripts.endpoint_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure, file_hash

NAME = "mixing_kicks"
CUTOFF = 2048
SEEDS = tuple(range(64101, 64133))
TIMES = (
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    36,
    40,
    44,
    48,
    56,
    64,
    80,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
)
COUNT = 8192
BATCH = 1024
FRACTIONS = (0.25, 0.5, 0.75)
MARGINS = (0.25, 0.5, 1.0, 1.5, 2.0)
REFERENCE = (1, 4, 16, 64, 256, 1024)
META = OUT / "mixing_growth"


def constants():
    path = META / "growth.csv"
    require(
        file_hash(path) == json.loads((META / "manifest.json").read_text())["files"][path.name],
        "Changed growth constants",
    )
    with path.open() as f:
        row = list(csv.DictReader(f))[-1]
    require(int(row["modes"]) == 192, "Missing largest estimate")
    return float(row["rate"]), float(row["spread"])


def power(logratio):
    return np.exp(-np.exp(np.minimum(2 * logratio, 7)))


def statistics(radii, rate):
    offsets = radii - rate * np.arange(radii.shape[1])
    peak = np.maximum.accumulate(offsets, axis=1)
    aggregate = 0.5 * np.logaddexp.accumulate(2 * offsets, axis=1)
    return offsets, peak, aggregate


def scores(m, spread, radii, offset, peak, aggregate):
    end = offset[:, m]
    scale = spread * sqrt(m)
    if m <= 96:
        for d in REFERENCE:
            yield "reference", d, "na", 1 - power(radii[:, m] - log(d))
    for frac in FRACTIONS:
        i = int(m * frac)
        part = offset[:, i]
        limit = 0.75 - asin(sqrt(frac)) / (2 * pi)
        yield "middle", frac, 0.5, 1 - power(part)
        yield "joint", frac, limit, 1 - power(end) * power(part)
        yield "joint_crossing", frac, limit, ((end >= 0) | (part >= 0)).astype(float)
    for c in (0.0, *MARGINS):
        threshold = scale * c
        yield "initial", c, ndtr(-c), 1 - power(end - threshold)
        yield "end_crossing", c, ndtr(-c), (end >= threshold).astype(float)
        if c > 0:
            yield "series", c, 2 * ndtr(-c), 1 - power(aggregate[:, m] - threshold)
            yield "peak_crossing", c, 2 * ndtr(-c), (peak[:, m] >= threshold).astype(float)


def assess(data, rate, spread):
    radii = data["logr"]
    offset, peak, aggregate = statistics(radii, rate)
    for i, m in enumerate(TIMES):
        cost = data["cost"][:, i]
        for name, value, limit, lost in scores(m, spread, radii, offset, peak, aggregate):
            require(np.all((lost >= 0) & (lost <= 1)), "Unbounded score")
            yield dict(
                t=m,
                mode=name,
                value=value,
                limit=limit,
                count=len(lost),
                total=lost.sum(),
                squares=lost @ lost,
                variation=cost.sum(),
            )


def run(seed, cdf, checks, env, args):
    tic = perf_counter()
    rate, spread = constants()
    archive = Archive(f"{NAME}/{seed}", args.replay)
    archive.save("kernel", diagnostics=checks)
    if seed == SEEDS[0]:
        archive.save("table", cdf=np.concatenate(cdf))
    rows = []
    for i in range(COUNT // BATCH):
        stream = seed * 100 + i
        data = paths.sample(stream, BATCH, TIMES, cdf)
        archive.save(f"batch_{i}", **data)
        rows.extend(dict(seed=seed, stream=stream, **r) for r in assess(data, rate, spread))
    sources = [
        Path(__file__),
        Path(paths.__file__),
        Path(paths.walk.__file__),
        env,
        META / "growth.csv",
        META / "manifest.json",
        ROOT / f"notes/{NAME}.md",
    ]
    archive.finish(dict(scores=rows), sources, seed=seed, rate=rate, spread=spread, count=COUNT)
    print(seed, len(rows), round(perf_counter() - tic, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4), required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    seeds = SEEDS[args.worker :: 4]
    folder = OUT / NAME
    env = folder / f"environment_{args.worker}.json"
    if not args.replay:
        folder.mkdir(exist_ok=True)
        with env.open("x") as f:
            json.dump(
                environment("cpu")
                | dict(
                    seeds=seeds,
                    scipy=scipy.__version__,
                    precision="Python integers for shifts, float64 for logs",
                ),
                f,
                indent=2,
            )
    meta = json.loads(env.read_text())
    require(
        meta["seeds"] == list(seeds)
        and meta["numpy"] == np.__version__
        and meta["scipy"] == scipy.__version__,
        "Changed environment",
    )
    cdf, diagnostics = paths.table(CUTOFF)
    for seed in seeds:
        run(seed, cdf, diagnostics, env, args)
