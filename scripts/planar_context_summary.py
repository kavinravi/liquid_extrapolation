"""Paired controller interventions with a common adjustment across five outcomes."""

import csv
import json
import math
from itertools import product
from statistics import fmean

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.planar_context import NAME, VERSIONS
from scripts.planar_contrasts import HYBRIDS, METRICS, PANELS, PARENT, SEEDS, TASKS, load, panels
from scripts.sweep_summary import OUT
from scripts.turn_contrasts import direction
from study.run import file_hash

ROOT = OUT / (NAME + "_replication")
VARIANTS = tuple(m + "_" + v for m, v in product(HYBRIDS, VERSIONS))
OUTCOMES = ("switch", "margin", "long", "chain", "consistency")


def read(parent, folder, seeds, versions=VERSIONS):
    base = load(OUT / parent, seeds)
    identity = json.loads((OUT / parent / "plan.json").read_text())["identity"]
    source = {}
    for seed in seeds:
        path = folder / str(seed) if len(seeds) > 1 else folder
        archive = json.loads((path / "manifest.json").read_text())
        scores = path / "scores.csv"
        require(
            archive["study"] == identity
            and archive["seed"] == seed
            and archive["files"][scores.name] == file_hash(scores),
            "Mismatched archive",
        )
        with scores.open() as f:
            expected = product(TASKS, HYBRIDS, versions)
            for row, (task, m, v) in zip(csv.DictReader(f), expected, strict=True):
                original = base[task, m, seed]
                t = "planar_" + task
                d = {k: original[k] if k.startswith("zero_") else float(row[k]) for k in METRICS}
                ok = d["id"] < 0.5 * d["zero_id"]
                require(
                    (t, seed, m, v, archive["keys"][t]["train"], str(ok))
                    == (
                        row["task"],
                        int(row["seed"]),
                        row["model"],
                        row["version"],
                        row["train_key"],
                        row["id_ok"],
                    )
                    and all(0 <= u < math.inf for u in d.values()),
                    "Invalid intervention",
                )
                d.update(id_ok=ok, first=original["first"])
                require(
                    (v != "full" or d == original)
                    and (v != "held" or all(d[k] == original[k] for k in ("id", "short", "long"))),
                    "Changed prediction",
                )
                source[task, m + "_" + v, seed] = d
    return panels(source, tuple(m + "_" + v for m, v in product(HYBRIDS, versions)), seeds)


def compute(data, seeds=SEEDS):
    require(set(data) == set(product(PANELS, VARIANTS, seeds)), "Wrong intervention grid")
    pairs = ((m, v, m + "_full", m + "_" + v) for m, v in product(HYBRIDS, VERSIONS[1:]))
    tests, draws = compare(data, seeds, pairs, OUTCOMES)
    require(len(tests) == 660, "Wrong family")
    return tests, draws


def compare(data, seeds, pairs, outcomes):
    tests, draws = [], []
    for panel, (m, v, left, right) in product(PANELS, pairs):
        tag = dict(panel=panel, model=m, control=v)
        start = len(draws)
        for s in seeds:
            a, b = data[panel, left, s], data[panel, right, s]
            q = all(r["first"] and r["id_ok"] for r in (a, b))
            metrics = {k: b[k] - a[k] for k in outcomes if k != "margin"}
            metrics["margin"] = metrics["switch"] - (b["id"] - a["id"])
            draws.append(tag | dict(seed=s, qualified=q) | metrics)
        group = draws[start:]
        for k in outcomes:
            target = "switch" if k == "margin" else k
            candidate, baseline = (
                fmean(data[panel, name, s][target] for s in seeds) for name in (left, right)
            )
            stats = statistics([d[k] for d in group], sum(d["qualified"] for d in group))
            tests.append(tag | dict(metric=k, candidate=candidate, baseline=baseline) | stats)
    holm(tests)
    switch = {}
    for r in tests:
        key = r["panel"], r["model"], r["control"]
        if r["metric"] == "margin":
            sign = direction({"margin_" + k: v for k, v in r.items()}, "margin_")
            r["both"] = bool(sign and sign == switch[key])
        else:
            sign = direction(r)
            if r["metric"] == "switch":
                switch[key] = sign
            r["both"] = None
        r["direction"] = sign
    return tests, draws


if __name__ == "__main__":
    for parent, folder, seeds in (("planar_pilot", OUT / NAME, (54991,)), (PARENT, ROOT, SEEDS)):
        data, means = read(parent, folder, seeds)
        write_csv(folder / "means.csv", means)
    tests, draws = compute(data)
    write_csv(ROOT / "contrasts.csv", tests)
    write_csv(ROOT / "contrast_seeds.csv", draws)
    for k in OUTCOMES:
        g = [r for r in tests if r["metric"] == k]
        print(
            k,
            len(g),
            sum(r["qualified"] == len(SEEDS) for r in g),
            [sum(r["direction"] == sign for r in g) for sign in (-1, 0, 1)],
            sum(bool(r["both"]) for r in g),
        )
