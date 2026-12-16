"""Independent votes, refit effects and error tails at fixed data budgets."""

import csv
import math
from collections import Counter, defaultdict
from itertools import product
from statistics import fmean

import numpy as np

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.endpoint_budget_run import NAME, SEEDS, pilot as b
from scripts.endpoint_noise_summary import direction
from scripts.endpoint_summary import read
from scripts.orbit_contrasts import statistics

ROOT = b.OUT / NAME
CASES = tuple(product(b.FIELDS, (2**j for j in b.POWER[:3]), b.p.NOISE, range(len(b.TIMES))))
PANELS = dict(all=b.FIELDS, original=b.FIELDS[:3], new=b.FIELDS[3:])
CONTROLS = ("drift", "narrow", "shared", "ode", "prior", "direct", "roll")
PAIRS = tuple(("guard", m) for m in CONTROLS) + tuple((m, m + "_half") for m in b.POLICIES)


def check(group, prior):
    require(set(group) == set(b.p.METHODS), "Missing candidate")
    selected = {}
    for k in (*b.POLICIES, "prior"):
        winners = [m for m, r in group.items() if r[k] == "True"]
        require(
            len(winners) == 1 and all(r[k] in ("True", "False") for r in group.values()),
            "Bad winner",
        )
        selected[k] = winners[0]
    best = group[selected["direct"]]
    require(
        selected["prior"] == prior
        and selected["roll"] == min(b.p.METHODS, key=lambda m: float(group[m]["late"]))
        and selected["guard"]
        == (selected["direct"] if float(best["margin"]) < -2.5 * float(best["se"]) else "drift"),
        "Inconsistent selection",
    )
    loss = {m: float(r["full"]) for m, r in group.items()}
    floor = min(loss.values())
    out = {m: (v, m) for m, v in loss.items()}
    for k, m in selected.items():
        out[k] = loss[m], m
        if k in b.POLICIES:
            out[k + "_half"] = float(group[m]["half"]), m
    return floor, out


def inputs(seed, lookup):
    groups = defaultdict(dict)
    for r in read(ROOT / str(seed), "scores"):
        key = r["field"], int(r["n"]), float(r["noise"]), int(r["q"])
        f, n, s, q = key
        m = r["method"]
        require(
            int(r["seed"]) == seed
            and 2 * n == int(r["total"])
            and 0 <= q < len(b.TIMES)
            and float(r["t"]) == b.TIMES[q]
            and m not in groups[key]
            and all(0 < float(r[k]) < math.inf for k in ("half", "full", "late"))
            and math.isfinite(float(r["margin"]))
            and 0 <= float(r["se"]) < math.inf,
            "Changed or duplicate case",
        )
        groups[key][m] = r
    require(groups.keys() == set(CASES), "Incomplete draw")
    for key, g in groups.items():
        f, n, s, q = key
        yield key, check(g, lookup[n, s, b.INDICES[q]])


def comparisons(data, seeds):
    draws, tests = [], []
    for (name, fields), (a, c) in product(PANELS.items(), PAIRS):
        keys = [k for k in CASES if k[0] in fields]
        settings = dict(panel=name, method=a, control=c)
        changes = []
        for seed in seeds:
            delta = fmean(math.log(data[seed, k, c] / data[seed, k, a]) for k in keys)
            draws.append(settings | dict(seed=seed, log_ratio=delta, ratio=math.exp(delta)))
            changes.append(delta)
        v = statistics(changes, len(seeds))
        tests.append(
            settings
            | v
            | dict(
                ratio=math.exp(v["benefit"]),
                ratio_low=math.exp(v["low"]),
                ratio_high=math.exp(v["high"]),
            )
        )
    holm(tests)
    for r in tests:
        r["direction"] = direction(r)
    return tests, draws


def describe(rows):
    losses, best, methods = zip(*rows, strict=True)
    counts = Counter(methods)
    regret = np.array(losses) / best
    return dict(
        n=len(rows),
        mse=fmean(losses),
        floor=fmean(best),
        regret=np.exp(np.mean(np.log(regret))),
        maximum=regret.max(),
        larger_ten=np.mean(regret > 10),
        matches=np.sum(regret == 1),
        **{"chose_" + m: counts[m] for m in b.p.METHODS},
    )


def run():
    with b.PRIOR.open() as f:
        lookup = {
            (int(r["n"]), float(r["noise"]), int(r["q"])): r["method"] for r in csv.DictReader(f)
        }
    data = {}
    groups = defaultdict(list)
    for seed in SEEDS:
        for key, (floor, items) in inputs(seed, lookup):
            field, n, s, q = key
            panel = "original" if field in PANELS["original"] else "new"
            for a, (value, m) in items.items():
                data[seed, key, a] = value
                for g in (field, panel, "all"):
                    for level in ((2 * n, s, b.TIMES[q]), (2 * n, "", ""), ("", "", "")):
                        groups[g, *level, a].append((value, floor, m))
    tests, draws = comparisons(data, SEEDS)
    means = [
        dict(panel=g, total=n, noise=s, t=t, method=a) | describe(rows)
        for (g, n, s, t, a), rows in groups.items()
    ]
    require(
        len(tests) == 30 and len(draws) == 1440 and len(means) == 9 * 22 * 17, "Incomplete results"
    )
    for name, rows in (("means", means), ("contrasts", tests), ("paired", draws)):
        write_csv(ROOT / (name + ".csv"), rows)
    print(len(means), len(tests), len(draws), sum(bool(r["direction"]) for r in tests))


if __name__ == "__main__":
    run()
