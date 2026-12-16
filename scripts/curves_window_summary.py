"""Reproduce the matched derivative-window comparisons and descriptive alignment diagnostics."""

import json
from itertools import combinations, product
from statistics import fmean

from harness.storage import require
from scripts import curves_active_summary as base, curves_window as study
from scripts.compare import write_csv


def pairs():
    diagonal = (*study.MODES, "fixed")
    for entry in study.SIZES:

        def item(left, right):
            return (*entry, left + "_" + right)

        for low, high in combinations(study.MODES, 2):
            for fixed in study.MODES:
                yield item(high, fixed), item(low, fixed)
                yield item(fixed, high), item(fixed, low)
        for low, high in combinations(diagonal, 2):
            yield item(high, high), item(low, low)
        budget, n, cap = entry
        if (budget, n // 2, cap) in study.SIZES:
            for m in diagonal:
                yield item(m, m), (budget, n // 2, cap, m + "_" + m)


def check(name, seeds):
    data = base.collect(name, seeds, study.designs)
    group = {}
    for seed in seeds:
        folder = study.OUT / name / str(seed)
        meta = json.loads((folder / "manifest.json").read_text())
        for r in base.tables(folder, meta, "angles"):
            spec = int(r["budget"]), int(r["nodes"]), int(r["cap"]), r["policy"]
            law, step = r["law"], int(r["step"])
            require(
                (law, spec, seed) in data and int(r["seed"]) == seed and 2 <= step <= spec[2],
                "Unknown fit",
            )
            x = group.setdefault((law, base.tag(spec), step), {})
            a = {
                f"{role}_{key}": float(r[f"{role}_{key}"])
                for role, key in product(("site", "partner"), ("mean", "min", "negative", "rms"))
            }
            require(
                seed not in x and all(-1 - 1e-12 <= v <= 1 + 1e-12 for v in a.values()), "Bad angle"
            )
            x[seed] = a
    expected = len(study.a.c.LAWS) * sum(i[2] - 1 for i in study.designs())
    require(
        len(group) == expected and all(set(v) == set(seeds) for v in group.values()),
        "Missing angles",
    )
    means = [
        dict(law=law, model=m, step=t, n=len(x))
        | {k: fmean(r[k] for r in x.values()) for k in x[seeds[0]]}
        for (law, m, t), x in group.items()
    ]
    write_csv(study.OUT / name / "alignment.csv", means)
    return data


if __name__ == "__main__":
    check(study.NAME, (study.PILOT,))
    data = check(study.FULL, study.SEEDS)
    for name, rows in zip(
        ("contrasts", "contrast_seeds"), base.compare(data, study.SEEDS, pairs, 128), strict=True
    ):
        write_csv(study.OUT / study.FULL / (name + ".csv"), rows)
        print(name, len(rows))
