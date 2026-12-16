"""Separate families for solver interventions and the measured reverse map."""

import argparse
import json
import math
from itertools import product
from statistics import fmean

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.orbit_contrasts import DESIGNS, NAME, PANELS, SEEDS, load, statistics
from scripts.sweep_summary import OUT
from study.run import file_hash

FOLDER = OUT / (NAME + "_intervention")
BRIDGE = OUT / (NAME + "_bridge")
PAIRS = (
    ("learned_4", "physical_4"),
    ("learned_2", "physical_2"),
    ("average_4", "fourier_4"),
    ("average_2", "fourier_2"),
    ("average_small_4", "fourier_small_4"),
)
TRANSFORMERS = (("liquid", "gru"), ("liquid", "swiglu"), ("cfc", "gru"))
OTHERS = TRANSFORMERS + (("consistent", "direct"), ("learned_4", "field"), ("learned_4", "joint"))


def contrasts():
    for a, b in PAIRS:
        yield a, b, "accurate", "adaptive_short", "adaptive_short"
        yield a, b, "train", "short", "swap"
        yield b, b, "deploy_control", "swap", "short"
        yield a, a, "deploy_candidate", "short", "swap"
        for k in ("velocity", "path_far_64"):
            yield a, b, k, k, k
    for a, b in OTHERS:
        for k in ("velocity", "path_long_64", "path_far_64"):
            yield a, b, k, k, k
    for a, b in TRANSFORMERS:
        for k in ("window_long_64", "window_far_64"):
            yield a, b, k, k, k


def read():
    cfg, parent = load(NAME)
    require(tuple(cfg["seeds"]) == SEEDS, "Changed seed set")
    meta = json.loads((FOLDER / "manifest.json").read_text())
    for name in ("scores.csv", "solvers.csv"):
        require(file_hash(FOLDER / name) == meta["files"][name], "Changed scores")
    data = dict(rows(FOLDER / "scores.csv"))
    require(data.keys() == parent.keys() and len(data) == 8448, "Missing forecast trials")
    solver = {}
    for key, r in rows(FOLDER / "solvers.csv"):
        k = (key, r["frame"], int(r["steps"]))
        require(k not in solver and r["trial"] == parent[key]["trial"], "Wrong intervention")
        solver[k] = r
    for key, r in data.items():
        require(parent[key]["study_id"] == meta["study"], "Different study")
        require(
            all(r[s] == parent[key][s] for s in ("trial", "id_ok", "attempt")),
            "Wrong qualification",
        )
        for a, b in PAIRS:
            if key[1] not in (a, b):
                continue
            frames = [m.split("_")[0] for m in (a, b)]
            for frame, steps in product(frames, (2, 4, 8)):
                v = solver.pop((key, frame, steps))
                if steps == int(key[1][-1]):
                    if frame == key[1].split("_")[0]:
                        require(
                            all(r[k] == v[k] for k in ("one", "second", "short", "long")),
                            "Original solver mismatch",
                        )
                    else:
                        r["swap"] = v["short"]
            require("swap" in r, "Missing swap")
    require(not solver, "Extra interventions")
    return data


def measured(data, p, d, m, s, k):
    group = [data[f"orbits_{f}_{d}", m, s] for f in PANELS[p]]
    values = [float(r[k]) for r in group]
    require(all(0 <= v < math.inf for v in values), "Invalid error")
    eligible = all(r["id_ok"] == "True" and r["attempt"] == "1" for r in group)
    return math.sqrt(fmean(v * v for v in values)), eligible


def outcome(r):
    scale = 0.01 if r["metric"] == "velocity" else 0.001
    if (
        r["p_holm"] > 0.05
        or r["qualified"] != r["n"]
        or abs(r["benefit"]) < max(scale, 0.1 * max(r["candidate"], r["baseline"]))
    ):
        return 0
    if r["low"] > 0 and r["wins"] > r["n"] / 2:
        return 1
    if r["high"] < 0 and r["n"] - r["wins"] - r["ties"] > r["n"] / 2:
        return -1
    return 0


def read_bridge():
    cfg, parent = load(NAME)
    meta = json.loads((BRIDGE / "manifest.json").read_text())
    require(
        tuple(cfg["seeds"]) == SEEDS
        and len(parent) == 8448
        and file_hash(BRIDGE / "scores.csv") == meta["files"]["scores.csv"],
        "Incorrect data",
    )
    data = {}
    for key, r in rows(BRIDGE / "scores.csv"):
        require(
            parent[key]["study_id"] == meta["study"]
            and all(r[k] == parent[key][k] for k in ("trial", "id_ok", "attempt")),
            "Wrong trial",
        )
        methods = data.setdefault(key, dict(id_ok=r["id_ok"], attempt=r["attempt"]))
        require(r["method"] not in methods, "Repeated prediction")
        methods[r["method"]] = r["rmse"]
    expected = {
        "id_ok",
        "attempt",
        "direct",
        "shift",
        "subtract",
        "after",
        "before",
        "corrected",
        "nearest",
        "oracle",
    }
    require(
        data.keys() == parent.keys() and all(set(r) == expected for r in data.values()),
        "Missing predictions",
    )
    return data, list(cfg["models"])


def bridge_contrasts(models):
    for p, d, arm in product(PANELS, DESIGNS, models):
        yield p, d, (arm, arm, "reverse", "before", "direct")
        yield p, d, (arm, arm, "corrected", "corrected", "direct")
        if d == "spread":
            for control in ("subtract", "after", "nearest"):
                yield p, d, (arm, arm, "before_" + control, "before", control)


def compute(data, bridge_models=None):
    tests, pairs = [], []
    if bridge_models is None:
        roster = list(product(PANELS, DESIGNS, contrasts()))
        size = 648
    else:
        roster = list(bridge_contrasts(bridge_models))
        size = 726
    require(len(roster) == len(set(roster)) == size, "Wrong comparisons")
    for p, d, (a, b, k, u, v) in roster:
        tags = dict(
            panel=p, design=d, model=a, control=b, metric=k, candidate_key=u, baseline_key=v
        )
        group = []
        for s in SEEDS:
            x, fit = measured(data, p, d, a, s, u)
            y, ok = measured(data, p, d, b, s, v)
            group.append(
                tags | dict(seed=s, candidate=x, baseline=y, benefit=y - x, eligible=fit and ok)
            )
        pairs.extend(group)
        stats = statistics([r["benefit"] for r in group], sum(r["eligible"] for r in group))
        tests.append(
            tags | {k: fmean(r[k] for r in group) for k in ("candidate", "baseline")} | stats
        )
    holm(tests)
    for r in tests:
        r["direction"] = outcome(r)
    return tests, pairs


def run(bridge):
    data, models = read_bridge() if bridge else (read(), None)
    tests, pairs = compute(data, models)
    folder = BRIDGE if bridge else FOLDER
    write_csv(folder / "comparisons.csv", tests)
    write_csv(folder / "paired.csv", pairs)
    print(len(pairs), [sum(r["direction"] == i for r in tests) for i in (-1, 0, 1)])
    if bridge:
        return
    for name, limit in (
        ("solver_delta", 1e-6),
        ("derivative_delta", 1e-4),
        ("velocity_delta", 1e-4),
    ):
        v = [float(r[name]) for r in data.values() if r.get(name)]
        require(all(math.isfinite(x) for x in v), "Bad diagnostic")
        print(name, len(v), max(v), sum(x > limit for x in v))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", action="store_true")
    run(**vars(parser.parse_args()))
