"""Descriptive checks on the physical solver swaps. Retain every fitted model."""

import json
import math
import re
from collections import defaultdict
from itertools import product
from statistics import fmean

from harness.storage import require
from scripts.compare import write_csv
from scripts.exposure_contrasts import load, rows
from scripts.orbit_forecast import TIMES
from scripts.sweep_summary import OUT
from scripts.torus_contrasts import NAME, SEEDS, oc
from src.pilot import ROOT
from study.run import file_hash

FOLDER = OUT / (NAME + "_intervention")
GROUPS = ("one", "second", "short", "long")
FULL = (
    "fourier_4",
    "average_4",
    "mean_4",
    "fourier_8",
    "average_8",
    "mean_8",
    "tangent_4",
    "rk4_2",
    "rk4_4",
    "iterate_2",
    "residual_2",
    "picard_mean_4_2",
    "picard_unit_4_2",
    "picard_zero_4_2",
)
TRANSFORMERS = ("swiglu", "liquid", "gru", "cfc")


def deployments(m):
    if m in (*TRANSFORMERS, "field", "direct", "consistent", "joint"):
        return ()
    if m.startswith(("flex_", "learned_", "physical_")):
        prefix = "flex_" if m.startswith("flex_") else ""
        return tuple(
            f"{prefix}{frame}_{step}" for frame in ("physical", "learned") for step in (2, 4, 8)
        )
    if "_small_" in m:
        return tuple(name[:-1] + "small_" + name[-1] for name in FULL)
    return FULL


def component(r, t):
    actual, adaptive, solver, cross = (
        float(r[k + t]) for k in ("", "adaptive_", "solver_", "cross_")
    )
    require(
        all(0 <= x < math.inf for x in (actual, adaptive, solver))
        and math.isclose(actual**2, adaptive**2 + solver**2 + cross, rel_tol=2e-10, abs_tol=2e-20)
        and abs(cross) <= 2 * adaptive * solver + 1e-15,
        "Invalid MSE partition",
    )
    return actual**2, adaptive**2, solver**2, cross


def read(raw=False):
    cfg, original = oc.load(NAME)
    require(
        len(original) == 8832 and tuple(cfg["seeds"]) == SEEDS and GROUPS == TIMES, "Wrong panel"
    )
    meta = json.loads((FOLDER / "manifest.json").read_text())
    sid = meta["study"]
    gate = dict(load(OUT / (NAME + "_scores"), sid))
    require(
        meta["replay"] == file_hash(OUT / NAME / "replay.json")
        and gate.keys() == original.keys()
        and meta["files"]["solvers.csv"] == file_hash(FOLDER / "solvers.csv"),
        "Unverified inputs",
    )
    scores = {}
    for key, r in load(FOLDER, sid):
        task, m, s = key
        parent = original[key]
        require(
            key not in scores
            and parent["study_id"] == sid
            and all(parent[k] == r[k] == gate[key][k] for k in ("trial", "attempt", "id_ok"))
            and bool(re.fullmatch("[0-9a-f]{64}", r["weights"]))
            and task == f"torus_{r['family']}_{r['drift']}"
            and r["attempt"] == "1",
            "Mismatched trial",
        )
        if raw:
            path = (
                ROOT
                / "results/local"
                / NAME
                / "trials"
                / task
                / str(s)
                / m
                / "attempt-001/weights.pt"
            )
            require(file_hash(path) == r["weights"], "Changed weights")
        drift = parent["id"] < float(gate[key]["constant_id"])
        require(
            str(drift) == gate[key]["drift_ok"]
            and (m in TRANSFORMERS) == bool(r["window_far_64"])
            and (bool(deployments(m)) or m == "field") == bool(r["adaptive_short"]),
            "Model family",
        )
        r["eligible"] = drift and r["id_ok"] == "True"
        scores[key] = r
    require(original.keys() == scores.keys(), "Incomplete predictions")
    expected = {(k, m) for k in scores for m in deployments(k[1])}
    require(len(expected) == 92928, "Wrong solver count")
    swapped = defaultdict(list)
    for k, r in rows(FOLDER / "solvers.csv"):
        task, m, _ = k
        deployed = r["deploy"]
        source = scores[k]
        require(
            (k, deployed) in expected
            and all(r[c] == source[c] for c in ("trial", "id_ok", "attempt", "drift", "family")),
            "Mismatched solver",
        )
        expected.remove((k, deployed))
        for t in TIMES:
            for name in (t, "solver_" + t):
                require(
                    0 <= float(r[name]) < math.inf and (deployed != m or source[name] == r[name]),
                    "Invalid solver replay",
                )
        for panel in ("all", task):
            swapped[panel, m, deployed].append((r, source))
    require(not expected, "Missing solver")
    return cfg, scores, swapped


def aggregate(sets):
    r = sets[0]
    result = dict(n=len(sets), qualified=sum(a["eligible"] for a in sets))
    for key in r:
        if (
            key in TIMES
            or key == "velocity"
            or key.startswith(("defect_", "path_", "window_", "adaptive_", "solver_"))
            and not key.endswith("delta")
        ):
            if not r[key]:
                continue
            v = [float(a[key]) for a in sets]
            require(all(0 <= x < math.inf for x in v), "Invalid error")
            result[key] = fmean(v)
        elif key.endswith("_delta"):
            v = [float(a[key]) for a in sets if a[key]]
            if v:
                require(all(0 <= x < math.inf for x in v), "Invalid accuracy check")
                result[key] = max(v)
    if r["adaptive_short"]:
        for t in TIMES:
            vals = list(zip(*(component(a, t) for a in sets), strict=True))
            for name, v in zip(
                ("actual_mse", "adaptive_mse", "solver_mse", "cross"), vals, strict=True
            ):
                result[f"{name}_{t}"] = fmean(v)
            result[f"negative_{t}"] = sum(x < 0 for x in vals[3])
            result[f"adaptive_wins_{t}"] = sum(a > b for a, b in zip(vals[0], vals[1], strict=True))
    return result


def run(raw=False):
    cfg, scores, swaps = read(raw)
    models, interventions = [], []
    for task, m in product(("all", *cfg["tasks"]), cfg["models"]):
        group = [
            scores[t, m, s] for t in (cfg["tasks"] if task == "all" else [task]) for s in SEEDS
        ]
        models.append(dict(task=task, model=m) | aggregate(group))
        for deploy in deployments(m):
            compared = swaps.pop((task, m, deploy))
            require(len(compared) == len(group), "Missing paired draw")
            row = dict(
                task=task,
                model=m,
                deploy=deploy,
                n=len(group),
                qualified=sum(a["eligible"] for a in group),
            )
            for t in TIMES:
                row[t] = fmean(float(v[t]) for v, _ in compared)
                row["solver_" + t] = fmean(float(v["solver_" + t]) for v, _ in compared)
                row["gain_" + t] = fmean(float(a[t]) - float(v[t]) for v, a in compared)
                row["wins_" + t] = sum(float(v[t]) < float(a[t]) for v, a in compared)
            interventions.append(row)
    require(
        not swaps and len(models) == 414 and len(interventions) == 4356, "Wrong number of summaries"
    )
    write_csv(FOLDER / "means.csv", models)
    write_csv(FOLDER / "deployment.csv", interventions)


if __name__ == "__main__":
    run()
