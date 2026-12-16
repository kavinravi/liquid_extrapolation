"""Paired comparisons over new synthetic training draws on one fixed measured schedule."""

import argparse
import csv
import json
import math
from itertools import combinations, product

import numpy as np

from harness.storage import require
from scripts.commission_controls import BLOCKS
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT
from scripts.tank_maps import GRIDS, RANDOM, eligible
from scripts.tank_transfer import FIXED, FOLDS

SEEDS = tuple(s for d in BLOCKS.values() for s in d)
NAMES = (
    "hold",
    "h1",
    "h2",
    "terminal",
    "split",
    "half",
    "quarter",
    "one",
    "interaction",
)
OWN = (
    ("hold", "floor"),
    ("split", "floor"),
    ("hold", "unchanged"),
    ("hold", "swap"),
    ("hold", "split"),
)
SCORES = GRIDS + (
    "h1",
    "h2",
    "interaction",
    "terminal",
    "floor",
    "swap",
    "movement",
    "command",
)


def collect(pilot):
    study = "context_basis" if pilot else "commission_dev_low"
    methods = eligible(
        json.loads((OUT.parent.parent / f"configs/{study}.json").read_text())["models"]
    )
    methods += ["init_" + m for m in RANDOM]
    seeds = tuple(range(75087, 75091)) if pilot else SEEDS
    data = {}
    floors = {}
    for key in ["tank_pilot"] if pilot else ["tank_a", "tank_b"]:
        with (OUT / (key + ".csv")).open() as f:
            for row in csv.DictReader(f):
                model, seed, omit = row["model"], int(row["seed"]), row["omit"]
                k = model, seed, omit
                v = {name: float(row[name]) for name in SCORES}
                v["passed"] = int(row["passed"])
                require(
                    v["passed"] in (0, 1)
                    and all(math.isfinite(x) for x in v.values())
                    and all(x >= 0 for m, x in v.items() if m != "interaction")
                    and math.isclose(
                        v["interaction"], v["h2"] - v["h1"], abs_tol=1e-12
                    ),
                    "Invalid tank scores",
                )
                require(
                    floors.setdefault(omit, v["floor"]) == v["floor"],
                    "Changed target bank",
                )
                require(model in FIXED or k not in data, "Repeated model")
                require(data.setdefault(k, v) == v, "Changed reference")
    need = set(product(methods, seeds, FOLDS)) | set(product(FIXED, [0], FOLDS))
    require(set(data) == need, "Incomplete transfer")
    panels = {}
    means = []
    for m in [*methods, *FIXED]:
        block = [[data[m, 0 if m in FIXED else s, k] for s in seeds] for k in FOLDS]
        a = panels[m] = {
            field: np.array([[r[field] for r in col] for col in block])
            for field in (*SCORES, "passed")
        }
        require(np.all(a["passed"] == a["passed"][0]), "Different gates")
        n = 1 if m in FIXED else len(seeds)
        means.append(
            dict(
                model=m,
                n=n,
                passed=int(a["passed"][0, :n].sum()),
                **{k: a[k][0].mean() for k in SCORES},
            )
        )
    write_csv(OUT / ("tank_pilot_means.csv" if pilot else "tank_means.csv"), means)
    return methods, panels


def cases(methods):
    for a, b in combinations([*methods, *FIXED], 2):
        if a in FIXED and b in FIXED:
            continue
        for k in NAMES:
            yield a, b, k, k
    for a in methods:
        for k, q in OWN:
            yield a, a, k, q


def compare(data, a, b, metric, ref):
    x, y = data[a], data[b]
    n = int((x["passed"][0] * y["passed"][0]).sum())
    diff = y[ref] - x[metric]
    loo = diff[1:].mean(1)
    return dict(
        model=a,
        control=b,
        metric=metric,
        ref=ref,
        target=x[metric][0].mean(),
        reference=y[ref][0].mean(),
        loo_min=loo.min(),
        loo_max=loo.max(),
        **statistics(diff[0], n),
    )


def direction(r):
    if r["qualified"] != r["n"] or r["p_holm"] > 0.05:
        return 0
    pos = r["benefit"] > 0
    sign = 1 if pos else -1
    worse = r["reference" if pos else "target"]
    size = 0.05 if r["metric"] == "interaction" else max(0.02, 0.1 * abs(worse))
    votes = r["wins"] if pos else r["n"] - r["wins"] - r["ties"]
    if (
        votes <= r["n"] // 2
        or sign * r["low" if pos else "high"] <= 0
        or sign * r["loo_min" if pos else "loo_max"] <= 0
        or abs(r["benefit"]) < size
    ):
        return 0
    return sign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    pilot, _ = collect(True)
    print(len(pilot), "pilot methods")
    if args.pilot:
        return
    methods, data = collect(False)
    all_cases = list(cases(methods))
    require(len(all_cases) == len(set(all_cases)) == 6640, "Changed contrasts")
    results = [compare(data, *key) for key in all_cases]
    holm(results)
    for r in results:
        r["direction"] = direction(r)
    write_csv(OUT / "tank_contrasts.csv", results)
    print(
        len(results),
        "comparisons",
        sum(abs(r["direction"]) for r in results),
        "decisions",
    )


if __name__ == "__main__":
    main()
