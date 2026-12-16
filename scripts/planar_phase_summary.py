"""Separate changes in parameter error from changes in forecast error."""

import csv
import json
import math
from itertools import product
from statistics import fmean

from harness.storage import require
from scripts import planar_context_summary as controllers
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.planar_contrasts import HYBRIDS, PANELS, PARENT, SEEDS, TASKS
from scripts.planar_phase import NAME, VERSIONS
from scripts.sweep_summary import OUT
from scripts.turn_contrasts import direction
from study.run import file_hash

METRICS = ("id", "switch", "short", "long", "chain")
CONTROLS = ("full", "mean") + VERSIONS[1:]


def diagnostics(folder, seeds):
    records = {}
    for seed in seeds:
        path = folder / str(seed) if len(seeds) > 1 else folder
        meta = json.loads((path / "manifest.json").read_text())
        p = path / "diagnostics.csv"
        require(meta["files"][p.name] == file_hash(p), "Changed diagnostics")
        with p.open() as f:
            for row, (t, m) in zip(csv.DictReader(f), product(TASKS, HYBRIDS), strict=True):
                key = "planar_" + t
                require(
                    (row["task"], int(row["seed"]), row["model"], row["train_key"])
                    == (key, seed, m, meta["keys"][key]["train"]),
                    "Mismatched diagnostic",
                )
                records[t, m, seed] = row
    values = {}
    for p, m, s in product(PANELS, HYBRIDS, seeds):
        rows = [records[t, m, s] for t in PANELS[p]]
        for k in ("rate", "phase"):
            ok = k != "phase" or all(int(r["nonzero"]) == 3 for r in rows)

            def pooled(tag):
                v = [float(r[k + "_" + tag]) for r in rows if r[k + "_" + tag] != ""]
                require(all(0 <= x < math.inf for x in v), "Nonfinite diagnostics")
                return math.sqrt(fmean(x * x for x in v)) if len(v) == len(rows) else None

            values[p, m, s, k] = (pooled("after"), pooled("before"), ok)
    return values


def differences(data, diag, p, m, v, k, seeds):
    for s in seeds:
        if v == "before":
            yield diag[p, m, s, k]
        else:
            a, b = (data[p, m + "_" + w, s] for w in ("joint", v))
            yield a[k], b[k], all(r["id_ok"] and r["first"] for r in (a, b))


def compute(data, diag, seeds=SEEDS):
    tests, draws = [], []
    comparisons = tuple(product(CONTROLS, METRICS)) + (("before", "rate"), ("before", "phase"))
    for p, m, (v, k) in product(PANELS, HYBRIDS, comparisons):
        tag = dict(panel=p, model=m, control=v, metric=k)
        a, b, q = zip(*differences(data, diag, p, m, v, k, seeds), strict=True)
        benefit = [
            y - x if x is not None and y is not None else None for x, y in zip(a, b, strict=True)
        ]
        for s, x, y, z, delta in zip(seeds, a, b, q, benefit, strict=True):
            draws.append(tag | dict(seed=s, candidate=x, baseline=y, qualified=z, benefit=delta))
        if None in benefit:
            require(k == "phase" and not all(q), "Missing measurement")
            tests.append(tag | dict(n=len(seeds), p=1.0, qualified=sum(q)))
        else:
            tests.append(
                tag | dict(candidate=fmean(a), baseline=fmean(b)) | statistics(benefit, sum(q))
            )
    require(len(tests) == 1848 and len(draws) == 1848 * len(seeds), "Wrong family")
    holm(tests)
    for r in tests:
        r["direction"] = direction(r) if "benefit" in r else 0
    return tests, draws


if __name__ == "__main__":
    for parent, name, seeds in (
        ("planar_pilot", NAME, (54991,)),
        (PARENT, NAME + "_replication", SEEDS),
    ):
        folder = OUT / name
        data, means = controllers.read(parent, folder, seeds, VERSIONS)
        write_csv(folder / "means.csv", means)
    original, _ = controllers.read(PARENT, controllers.ROOT, SEEDS)
    tests, draws = compute(data | original, diagnostics(folder, seeds))
    write_csv(folder / "contrasts.csv", tests)
    write_csv(folder / "contrast_seeds.csv", draws)
    for k in (*METRICS, "rate", "phase"):
        g = [r for r in tests if r["metric"] == k]
        print(
            k,
            len(g),
            sum(r["qualified"] == len(SEEDS) for r in g),
            [sum(r["direction"] == i for r in g) for i in (-1, 0, 1)],
        )
