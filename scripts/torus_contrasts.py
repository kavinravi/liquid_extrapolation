"""Paired effects for the independent physical flows, including both ID criteria."""

import csv
import json
import math
from itertools import product

from harness.storage import require
from scripts import orbit_contrasts as oc
from scripts.compare import write_csv
from scripts.exposure_contrasts import load
from scripts.sweep_summary import OUT
from study.run import file_hash

NAME = "torus_replication"
SEEDS = tuple(range(46001, 46025))
FAMILIES = ("shear", "cells", "coupled", "vortices")
DRIFTS = ("unit", "oblique")


def contrasts(models):
    for m in models:
        if m != "mean_4":
            yield "mean_4", m
    for a, b in (
        ("liquid", "gru"),
        ("liquid", "swiglu"),
        ("cfc", "gru"),
        ("consistent", "direct"),
        ("learned_4", "physical_4"),
        ("learned_2", "physical_2"),
        ("flex_learned_4", "flex_physical_4"),
        ("flex_learned_4", "learned_4"),
        ("flex_physical_4", "physical_4"),
    ):
        yield a, b
    for level in ("2", "4", "8", "small_4"):
        yield "average_" + level, "fourier_" + level
        if level != "4":
            yield "mean_" + level, "average_" + level
            yield "mean_" + level, "fourier_" + level
    for rule in ("average", "fourier"):
        yield rule + "_4", rule + "_small_4"
    for step, budget in (("1", "4"), ("2", "8")):
        p = "picard_mean_4_" + step
        for control in (
            "picard_unit_4_" + step,
            "picard_zero_4_" + step,
            "picard_mean_3_" + step,
            "picard_mean_2_" + step,
            "residual_" + step,
            "rk4_" + str(int(step) * 2),
            "average_" + budget,
            "fourier_" + budget,
        ):
            yield p, control
        if budget != "4":
            yield p, "mean_" + budget
        yield "residual_" + step, "rk4_" + str(int(step) * 2)
    for rule in ("picard_mean_4", "residual", "iterate"):
        yield rule + "_2", rule + "_1"
    yield "iterate_1", "rk4_1"
    yield "iterate_2", "rk4_2"


def direction(r, prefix=""):
    def v(k):
        return r[prefix + k]

    if v("qualified") != v("n") or v("p_holm") > 0.05 or abs(v("benefit")) < 0.00025:
        return 0
    if not prefix and abs(v("benefit")) < 0.1 * max(r["candidate"], r["baseline"]):
        return 0
    if v("wins") > v("n") / 2 and v("low") > 0:
        return 1
    if v("n") - v("ties") - v("wins") > v("n") / 2 and v("high") < 0:
        return -1
    return 0


def compute(cfg, trials, scored, systems):
    models = cfg["models"]
    tasks = {f"torus_{f}_{d}" for f, d in product(FAMILIES, DRIFTS)}
    pairs = tuple(contrasts(models))
    require(
        tuple(cfg["seeds"]) == SEEDS
        and len(models) == 46
        and set(cfg["tasks"]) == tasks
        and set(trials) == set(product(tasks, models, SEEDS))
        and set(systems) == set(product(tasks, SEEDS))
        and len(pairs) == len(set(map(frozenset, pairs))) == 90,
        "Wrong replication grid",
    )
    data = {}
    for (task, m, s), r in scored:
        _, f, d = task.split("_")
        key = f, d, m, s
        original = trials[task, m, s]
        base = systems[task, s]
        require(
            key not in data
            and r["family"] == f
            and r["drift"] == d
            and all(r[k] == original[k] for k in ("trial", "attempt", "id_ok")),
            "Wrong or repeated fit",
        )
        for k in oc.ENDPOINTS:
            require(
                float(r[k]) == original[k]
                and float(r["constant_" + k]) == float(base[k])
                and 0 <= float(base[k]) < math.inf,
                "Endpoint mismatch",
            )
        ok = original["id"] < float(base["id"])
        require(r["drift_ok"] == str(ok), "Incorrect drift qualification")
        data[key] = a = oc.pool([original])
        a["id_ok"] &= ok
    require(len(data) == len(trials), "Missing scores")
    roster = ((f, d, m, d, c) for f, d, (m, c) in product(FAMILIES, DRIFTS, pairs))
    tests, draws = oc.paired(roster, data, SEEDS)
    require(len(tests) == 720 and len(draws) == 17280, "Wrong comparison count")
    for r in tests:
        # Use the prespecified symmetric thresholds for this replication.
        del r["passes"], r["larger"]
        r["direction"] = direction(r)
        r["excess"] = direction(r, "margin_")
        r["both"] = r["direction"] != 0 and r["excess"] == r["direction"]
    return tests, draws


def main():
    cfg, trials = oc.load(NAME)
    folder = OUT / (NAME + "_scores")
    meta = json.loads((folder / "manifest.json").read_text())
    require(file_hash(folder / "systems.csv") == meta["files"]["systems.csv"], "Changed systems")
    systems = {}
    with (folder / "systems.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["task"], int(r["seed"])
            require(key not in systems, "Repeated system")
            systems[key] = r
    tests, draws = compute(
        cfg, trials, load(folder, next(iter(trials.values()))["study_id"]), systems
    )
    write_csv(OUT / NAME / "contrasts.csv", tests)
    write_csv(OUT / NAME / "contrast_seeds.csv", draws)
    print(
        len(tests),
        sum(r["qualified"] == 24 for r in tests),
        [sum(r["direction"] == k for r in tests) for k in (-1, 0, 1)],
        sum(r["both"] for r in tests),
    )


if __name__ == "__main__":
    main()
