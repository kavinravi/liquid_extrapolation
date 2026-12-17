"""Reconcile every file score and pooled field error using the compact reports."""

import csv
from math import isclose, sqrt
from statistics import fmean

from harness.storage import require
from rings.data import split
from scripts.compare import write_csv
from scripts.held_summary import read, save
from scripts.ring_controls import SCORES, RIDGE, TREES
from scripts.sweep_summary import OUT

COUNTS = dict(id=12, slow=6, fast=18, pwm=35)
PER_FILE = ("rmse", "work", "dense")


def labels():
    names = {}
    pairs = set()
    with (OUT / "ring_control_cases.csv").open() as f:
        for r in csv.DictReader(f):
            k, i, n = r["split"], int(r["index"]), r["name"]
            require(
                split(n) == k and names.setdefault((k, i), n) == n, "Invalid recording"
            )
            p = (k, i, r["model"])
            require(p not in pairs, "Duplicated baseline")
            pairs.add(p)
    require(
        pairs
        == {
            (k, i, m)
            for k, v in COUNTS.items()
            for i in range(v)
            for m in (*RIDGE, TREES)
        }
        and len(set(names.values())) == sum(COUNTS.values()),
        "Wrong reference set",
    )
    return names


def check(row, items, k):
    rms = sqrt(fmean(a["rmse"] ** 2 for a in items))
    require(
        isclose(row[k + "_rmse"], rms, rel_tol=1e-8, abs_tol=1e-8),
        "Unmatched field error",
    )
    for j in ("work", "dense"):
        ys = [r[j] for r in items]
        require(
            min(ys) - 1e-9 <= row[k + "_" + j] <= max(ys) + 1e-9,
            "Invalid weighted loss",
        )
    row[k + "_cross"] = int(row["passed"] and row[k + "_floor"] - rms >= 1e-5)


def report():
    names = labels()
    fields = {(k, m): k + "_" + m for k in COUNTS for m in (*SCORES, "first", "repeat")}
    fields.update({(k, f"{m}_{i}"): f"{k}_{m}_{i}" for k, i in names for m in PER_FILE})
    study = "ring_pilot"
    cfg, trials = read(study, fields)
    cases = []
    fixed = {}
    for (task, model, seed), r in trials.items():
        require(r["passed"] == (r["id_rmse"] < r["id_zero"] * 0.5), "Validation gate")
        for k, n in COUNTS.items():
            for m in ("floor", "zero", "sampling"):
                v = r[k + "_" + m]
                require(fixed.setdefault((k, m), v) == v, "Reference changed")
            items = [
                dict(
                    task=task,
                    model=model,
                    seed=seed,
                    split=k,
                    index=i,
                    name=names[k, i],
                    **{s: r.pop(f"{k}_{s}_{i}") for s in PER_FILE},
                )
                for i in range(n)
            ]
            check(r, items, k)
            cases.extend(items)
    with (OUT / "ring_controls.csv").open() as f:
        for r in csv.DictReader(f):
            for m in ("floor", "zero", "sampling"):
                require(
                    float(r[m]) == fixed[r["split"], m], "Different evaluation points"
                )
    write_csv(OUT / study / "cases.csv", cases)
    means = save(study, cfg, trials)
    print(len(trials), len(means), len(cases))


if __name__ == "__main__":
    report()
