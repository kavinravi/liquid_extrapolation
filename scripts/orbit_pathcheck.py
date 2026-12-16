"""Check every saved path, endpoint and intervention from arrays alone, with NumPy."""

import argparse
import csv
import json
from collections import Counter
from itertools import product
from math import isclose

import numpy as np

from harness.storage import require
from scripts.exposure_contrasts import rows
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import file_hash


def score(x, y, v):
    e = np.sqrt(np.mean((x - y) ** 2))
    require(isclose(float(v), e, abs_tol=1e-13, rel_tol=1e-12), "Different RMSE")


def check(f, arm, trial, variants):
    def get(name):
        return f[arm + "__" + name]

    times = ("one", "second", "short", "long")
    p = get("prediction")
    y = f["goal"]
    score(get("rate"), f["velocity"], trial["velocity"])
    for i, t in enumerate(times):
        score(p[i], y[i], trial[t])
    d = get("full") - p[:3] - get("tail")
    for i, t in enumerate(times[:3]):
        score(d[i] * np.sqrt(3 - f["t"][i]), 0, trial["defect_" + t])
    for n in (1, 4, 16, 64):
        truth = f["target" + str(n)]
        for label in ("path", "window") if trial.get("window_far_1") else ("path",):
            pred = get(label + str(n))
            require(pred.shape == truth.shape == (n, 2, 128, 2), "Wrong paths")
            for i, k in enumerate(("long", "far")):
                col = f"{label}_{k}_{n}"
                score(pred[-1, i], truth[-1, i], trial[col])
                peak = np.max(abs(pred[:, i] - truth[:, i]))
                require(peak == float(trial[col + "_peak"]), "Different peak")
    if not trial.get("adaptive_short"):
        return
    sol = get("adaptive")
    for i, t in enumerate(times):
        score(sol[i], y[i], trial["adaptive_" + t])
    if trial.get("solver_delta"):
        require(
            np.max(abs(sol[:, :8] - get("check"))) == float(trial["solver_delta"]), "Check solve"
        )
    if arm == "field":
        return
    for frame, n in product(
        ("learned", "physical")
        if arm.startswith(("learned", "physical"))
        else ("fourier", "average"),
        (2, 4, 8),
    ):
        alt = get(f"{frame}_{n}")
        row = variants.pop((trial["trial"], frame, n))
        if frame == arm.split("_")[0] and n == int(arm[-1]):
            np.testing.assert_array_equal(alt, p)
        for i, t in enumerate(times):
            score(alt[i], y[i], row[t])
            score(alt[i], sol[i], row["solver_" + t])


def run(name):
    report = OUT / name / "report"
    entry = index(report)
    parent = dict(rows(report / "trials.csv"))
    cfg = json.loads((report / "study.json").read_text())["config"]
    out = OUT / (name + "_intervention")
    meta = json.loads((out / "manifest.json").read_text())
    require(meta["study"] == entry["id"], "Wrong parent")
    for k, v in meta["files"].items():
        folder = ROOT / "results/local" / out.name if k.startswith("raw/") else out
        require(file_hash(folder / k) == v, "Changed data")
    actual = dict(rows(out / "scores.csv"))
    require(actual.keys() == parent.keys(), "Incomplete trial set")
    variants = {}
    if "solvers.csv" in meta["files"]:
        with (out / "solvers.csv").open() as f:
            for row in csv.DictReader(f):
                key = (row["trial"], row["frame"], int(row["steps"]))
                require(key not in variants, "Duplicate swap")
                variants[key] = row
    count = Counter()
    for s in cfg["seeds"]:
        seen = {}
        for task in cfg["tasks"]:
            _, family, design = task.split("_")
            stem = ROOT / "results/local" / out.name / "raw" / f"{task}-{s}"
            with np.load(stem.with_suffix(".npz"), allow_pickle=False) as f:
                require(
                    f["x"].shape == (128, 2) and f["t"].shape == (4, 128, 1),
                    "Wrong starts or times",
                )
                for k in ("x", "total", "steps1", "steps4", "steps16", "steps64", "t", "r", "goal"):
                    key = (
                        k,
                        design if k in ("t", "r", "goal") else None,
                        family if k == "goal" else None,
                    )
                    v = f[k]
                    np.testing.assert_array_equal(v, seen.setdefault(key, v))
                    if k in ("t", "r", "goal"):
                        alt = family if k == "goal" else None
                        i = [j for j in range(len(v)) if j != 1]
                        np.testing.assert_array_equal(v[i], seen.setdefault((k, alt), v[i]))
                for n in (1, 4, 16, 64):
                    h = f["steps" + str(n)]
                    require(h.min() > 0 and (n < 16 or h.max() < 1), "Invalid subdivisions")
                    np.testing.assert_allclose(h.sum(0), f["total"], rtol=0, atol=3e-14)
                    np.testing.assert_allclose(
                        f["target" + str(n)][-1], f["target1"][0], rtol=0, atol=2e-12
                    )
                for arm in cfg["models"]:
                    key = task, arm, s
                    trial = actual[key]
                    require(
                        all(parent[key][k] == trial[k] for k in ("trial", "id_ok", "attempt")),
                        "Wrong row identity",
                    )
                    p = (
                        ROOT
                        / "results/local"
                        / name
                        / "trials"
                        / task
                        / str(s)
                        / arm
                        / f"attempt-{int(trial['attempt']):03d}"
                    )
                    require(file_hash(p / "weights.pt") == trial["weights"], "Wrong model")
                    check(f, arm, trial, variants)
                    count["trials"] += 1
                    count["paths"] += 128 * 2 * 4 * (2 if trial.get("window_far_1") else 1)
        print(s, dict(count), flush=True)
    require(not variants, "Extra solver row")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("orbit_pilot", "orbit_integrators", "orbit_replication"))
    run(**vars(parser.parse_args()))
