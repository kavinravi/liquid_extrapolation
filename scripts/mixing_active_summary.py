"""Audit paired measurement budgets, conditional forecast losses and precision checks."""

import csv
import json
from itertools import pairwise, product
from math import log10
from statistics import fmean, median

from harness.storage import require
from scripts import mixing_active as study
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT
from study.run import file_hash

CONDITIONS = tuple((n, l0, p) for n, (l0, p) in product(study.BUDGETS, study.DESIGNS))
HORIZONS = tuple(k for k in study.LENGTHS if k >= 48)
ZERO = (0, 0, "zero")


def tables(path, meta, name):
    p = path / (name + ".csv")
    require(file_hash(p) == meta["files"][p.name], "Changed active results")
    with p.open() as f:
        yield from csv.DictReader(f)


def key(row):
    return int(row["labels"]), int(row["cap"]), row["policy"]


def read(folder, seeds, conditions=CONDITIONS):
    estimates, scores = {}, {}
    for seed in seeds:
        path = OUT / folder / str(seed)
        meta = json.loads((path / "manifest.json").read_text())
        require(seed == meta["seed"] and meta["cases"] == study.CASES, "Wrong test draws")
        for condition, r in zip(conditions, tables(path, meta, "estimates"), strict=True):
            n, cap, policy = condition
            if policy == "single":
                tokens = n
            else:
                initial, alloc = study.d.allocation(n, cap)
                tokens = 8 * initial + sum(4 * i * v for i, v in enumerate(alloc, 1))
            require(
                seed == int(r["seed"])
                and condition == key(r)
                and tokens == int(r["tokens"])
                and 0 <= float(r["error"]) <= 6.284
                and 0 < float(r["radius"]),
                "Wrong training policy",
            )
            estimates[condition, seed] = dict(
                tokens=tokens,
                error=float(r["error"]),
                radius=float(r["radius"]),
                condition=float(r["condition"]),
                standardized=float(r["standardized"]),
            )
        grid = product(conditions, study.LENGTHS, study.HEADS)
        for (condition, n, head), r in zip(grid, tables(path, meta, "scores"), strict=True):
            require(
                (int(r["seed"]), key(r), int(r["length"]), r["head"]) == (seed, condition, n, head)
                and 0 <= float(r["mse"]) <= 4 + 1e-12
                and 0 <= float(r["coverage"]) <= 1
                and 0 <= float(r["mean_gap"]) <= float(r["max_gap"]) + 1e-15,
                "Invalid forecast score",
            )
            scores[condition, seed, n, head] = {
                k: float(r[k]) for k in ("mse", "coverage", "mean_gap", "max_gap", "large_gap")
            }
    return estimates, scores


def summarize(estimates, scores, seeds, conditions=CONDITIONS):
    fits, risks = [], []
    for c in conditions:
        n, cap, policy = c
        est = [estimates[c, s] for s in seeds]
        tag = dict(labels=n, cap=cap, policy=policy, tokens=est[0]["tokens"], draws=len(seeds))
        error = [r["error"] for r in est]
        fits.append(
            tag
            | dict(
                error=fmean(error),
                median=median(error),
                max_error=max(error),
                log10_error=fmean(log10(max(x, 1e-16)) for x in error),
                median_radius=median(r["radius"] for r in est),
                max_condition=max(r["condition"] for r in est),
                max_standardized=max(r["standardized"] for r in est),
            )
        )
        for t, h in product(study.LENGTHS, study.HEADS):
            group = [scores[c, s, t, h] for s in seeds]
            risks.append(
                tag
                | dict(
                    length=t,
                    head=h,
                    mse=fmean(r["mse"] for r in group),
                    median=median(r["mse"] for r in group),
                    worst=max(r["mse"] for r in group),
                    coverage=fmean(r["coverage"] for r in group),
                    large_gap=int(sum(r["large_gap"] for r in group)),
                    max_word_gap=max(r["max_gap"] for r in group),
                    max_mean_gap=max(r["mean_gap"] for r in group),
                )
            )
    return fits, risks


def pairs():
    lo, hi = study.BUDGETS
    for n in study.BUDGETS:
        for cap in study.CAPS:
            a = (n, cap, "adaptive")
            for control in ("fixed", "spread", "once"):
                yield a, (n, cap, control)
            yield a, (n, 1, "single")
            yield (n, cap, "spread"), (n, cap, "fixed")
            yield (n, cap, "once"), (n, cap, "spread")
        for short, long in pairwise(study.CAPS):
            for p in ("spread", "adaptive"):
                yield (n, long, p), (n, short, p)
    for cap in study.CAPS:
        yield (lo, cap, "adaptive"), (hi, cap, "spread")
    for n, cap in product(study.BUDGETS, study.CAPS):
        yield (n, cap, "adaptive"), ZERO


def value(estimates, scores, c, s, t):
    if c == ZERO:
        return 1.0, True
    if t == 0:
        return log10(max(estimates[c, s]["error"], 1e-16)), True
    d = scores[c, s, t, "soft"]
    return d["mse"], scores[c, s, 4, "soft"]["mse"] < 0.25 and d["mean_gap"] < 0.001


def compute(estimates, scores, seeds=study.SEEDS, comparisons=pairs, expected=(72, 784)):
    tests, draws = [], []
    roster = list(comparisons())
    require(len(roster) == len(set(map(frozenset, roster))) == expected[0], "Wrong comparisons")
    for a, b in roster:
        tag = dict(
            labels=a[0], cap=a[1], policy=a[2], control_labels=b[0], control_cap=b[1], control=b[2]
        )
        results = [tag | dict(seed=s) for s in seeds]
        for t in HORIZONS if b == ZERO else (0, *HORIZONS):
            metric = str(t) if t else "log10_phase_error"
            diffs, left, right = [], [], []
            count = 0
            for item in results:
                x, u = value(estimates, scores, a, item["seed"], t)
                y, v = value(estimates, scores, b, item["seed"], t)
                diffs.append(y - x)
                left.append(x)
                right.append(y)
                item[metric] = y - x
                item["qualified_" + metric] = u and v
                count += int(u and v)
            x, y = fmean(left), fmean(right)
            bound = max(0.01, 0.10 * max(x, y)) if t else 0.10
            tests.append(
                tag
                | dict(metric=metric, candidate=x, baseline=y, threshold=bound)
                | statistics(diffs, count)
            )
        draws.extend(results)
    require(len(tests) == expected[1], "Wrong test count")
    holm(tests)
    for r in tests:
        sign = 1 if r["benefit"] > 0 else -1
        wins = r["wins"] if sign > 0 else r["n"] - r["wins"] - r["ties"]
        passes = (
            r["qualified"] == r["n"]
            and wins > r["n"] / 2
            and abs(r["benefit"]) >= r["threshold"]
            and (r["low"] > 0 if sign > 0 else r["high"] < 0)
            and r["p_holm"] <= 0.05
        )
        r["direction"] = sign if passes else 0
    return tests, draws


def report(pilot, pilot_seed, replication, conditions, comparisons, expected):
    name = pilot + "_replication"
    for folder, seeds in ((pilot, (pilot_seed,)), (name, replication)):
        fits, scores = read(folder, seeds, conditions)
        tables = summarize(fits, scores, seeds, conditions)
        for key0, rows in zip(("fits", "means"), tables, strict=True):
            write_csv(OUT / folder / (key0 + ".csv"), rows)
    tests, draws = compute(fits, scores, replication, comparisons, expected)
    write_csv(OUT / name / "contrasts.csv", tests)
    write_csv(OUT / name / "contrast_seeds.csv", draws)
    print(len(tests), sum(bool(r["direction"]) for r in tests))


if __name__ == "__main__":
    report(study.PILOT, 59291, study.SEEDS, CONDITIONS, pairs, (72, 784))
