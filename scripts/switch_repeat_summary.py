"""Compare the exact posterior on matched repeated starts with a finite-sample lower bound."""

import csv
import json
import math
from itertools import product
from statistics import mean

from harness.storage import require
from scripts import switch_repeat_bayes as study
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from study.run import file_hash


def lower(n, r, k):
    cells, w, u, c, _ = study.law(n, k)
    m2, m4, m6 = (2 * (1 - 0.5 ** (i + 1)) / (i + 1) for i in (2, 4, 6))
    a = (w * u / c) ** 2
    x = n / 2 * (w * w * u * u / c**2) ** 2 * (m4 / 4 + w * w * m6 / 36)
    y = min(
        n * a * m2 / 2, n * a * a / 4 * (4.5 * (m4 + (r - 1) * m2 * m2) + (n - r) / cells * m2 * m2)
    )
    return math.exp(-x - y)


def designs(counts):
    for n in counts:
        for r in study.sizes(n):
            for k in sorted({1, r}):
                yield n, r, k


def records(folder, seeds, counts):
    meta = json.loads((folder / "manifest.json").read_text())
    path = folder / "scores.csv"
    require(
        meta["seeds"] == list(seeds)
        and meta["counts"] == list(counts)
        and file_hash(path) == meta["files"][path.name],
        "Changed scores",
    )
    grid = product(seeds, designs(counts), (0, 1), study.METHODS)
    with path.open() as f:
        for (seed, key, w, m), r in zip(grid, csv.DictReader(f), strict=True):
            n, repeats, k = key
            j, speed, nu, c, h = study.law(n, k)
            floats = {
                name: float(r[name])
                for name in (*study.HORIZONS, "belief", "wrong", "projected", "full_gap")
            }
            require(
                (
                    int(r["seed"]),
                    int(r["n"]),
                    int(r["repeats"]),
                    int(r["cap"]),
                    int(r["world"]),
                    r["method"],
                )
                == (seed, *key, w, m)
                and (
                    int(r["cells"]),
                    float(r["speed"]),
                    float(r["alt_speed"]),
                    float(r["nu"]),
                    float(r["horizon"]),
                )
                == (j, speed, speed / c, nu, h)
                and int(r["unique_inputs"]) * repeats == n
                and 0 <= int(r["seen"]) <= min(j, n // repeats)
                and 0 <= floats["belief"] <= 1
                and floats["wrong"] in (0.0, 0.5, 1.0)
                and all(0 <= v <= 4 + 1e-12 for v in floats.values())
                and floats["projected"] <= floats["full"] + 1e-12,
                "Invalid forecast",
            )
            if m == "bayes":
                p = floats["belief"]
                require(
                    float(r["remaining"]) == 4 * p * (1 - p)
                    and 0 <= float(r["posterior_risk"]) <= 4,
                    "Wrong variance",
                )
                floats.update(
                    remaining=float(r["remaining"]), posterior_risk=float(r["posterior_risk"])
                )
            yield (key, m), floats


def summarize(pilot):
    name = study.PILOT if pilot else study.NAME
    seeds = study.PILOT_SEEDS if pilot else study.DRAWS
    counts = study.COUNTS[:2] if pilot else study.COUNTS
    out = OUT / name
    groups = {}
    for worker in range(1 if pilot else 4):
        for key, vals in records(out / str(worker), seeds if pilot else seeds[worker::4], counts):
            groups.setdefault(key, []).append(vals)
    grid = list(designs(counts))
    require(len(grid) == (28 if pilot else 43), "Invalid grid")
    width = math.sqrt(math.log(2 * len(grid) / 0.05) / (2 * len(seeds)))
    summary, band = [], {}
    for key, m in product(grid, study.METHODS):
        n, r, k = key
        g = groups[key, m]
        require(len(g) == 2 * len(seeds), "Missing pair")
        row = dict(n=n, repeats=r, cap=k, method=m, draws=len(seeds))
        row.update({field: mean(a[field] for a in g) for field in g[0]})
        if m == "bayes":
            row["lower_bound"] = lower(n, r, k)
            if not pilot:
                val = row["remaining"]
                lo, hi = band[key] = max(0, val - width), min(1, val + width)
                row.update(low=lo, high=hi, above=bool(lo > 0.70) if k == r else "")
        summary.append(row)
    write_csv(out / "means.csv", summary)
    if not pilot:
        pairs = []
        for n in counts:
            for base in (1, n):
                gap = band[n, base, 1][0] - band[n, 256, 1][1]
                pairs.append(dict(n=n, repeats=256, control=base, gap=gap, passes=gap >= 0.05))
        write_csv(out / "decisions.csv", pairs)
    return summary


if __name__ == "__main__":
    for pilot in (True, False):
        print(pilot, len(summarize(pilot)))
