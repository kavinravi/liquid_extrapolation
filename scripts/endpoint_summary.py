"""Paired, descriptive comparisons on the same training banks and physical queries."""

import csv
import json
import math
from itertools import combinations, product
from statistics import fmean

import numpy as np
from scipy.stats import t

from harness.storage import require
from scripts import torus_diagnostics as td
from scripts.compare import write_csv
from scripts.endpoint_replication import INITIAL, LENGTHS, NAME, OUT, PARENT, SEEDS, id_error
from study.run import file_hash

ROOT = OUT / NAME
METRICS = (*td.TIMES, "velocity", "id_rmse")
STEPS = {(m, 0): m for m in INITIAL}
STEPS.update({(m, i): f"{m}-{i}" for m, n in LENGTHS.items() for i in range(1, n + 1)})
CHECKED = {*INITIAL[1:], "project-4", "gn_weak-4", "gn_empirical-4", "gn_drift-8"}


def read(path, key):
    meta = json.loads((path / "manifest.json").read_text())
    table = path / (key + ".csv")
    require(file_hash(table) == meta["files"][table.name], "Changed " + str(table))
    with table.open() as f:
        return list(csv.DictReader(f))


def check_errors(r, prefix=""):
    a = {m: float(r[prefix + m]) for m in td.TIMES}
    a["velocity"] = float(r["velocity"])
    a["id_rmse"] = id_error(a)
    require(all(0 <= v < math.inf for v in a.values()), "Invalid RMSE")
    return a


def validate(folder, seed, keys):
    meta = json.loads((folder / "manifest.json").read_text())
    require(meta["seed"] == seed and meta["train"] == keys, "Mismatched training bank")
    data = {}
    checks = {}
    for key, methods, out in (
        ("scores", STEPS.values(), data),
        ("precision", CHECKED, checks),
    ):
        expected = set(product(keys, methods))
        for r in read(folder, key):
            task = r["task"]
            name = STEPS[r["method"], int(r["iteration"])]
            require(
                int(r["seed"]) == seed and keys[task] == r["train"] and (task, name) in expected,
                "Duplicate or unknown panel",
            )
            expected.remove((task, name))
            out[task, name] = r
        require(not expected, "Incomplete panel")
    scores = {}
    for (task, name), r in data.items():
        a = check_errors(r)
        qualified = a["id_rmse"] < min(float(r["drift_id"]), float(r["bare_id"]) / 2)
        require(
            a["id_rmse"] == float(r["id_rmse"])
            and data[task, "drift"]["id_rmse"] == r["drift_id"]
            and data[task, "drift"]["bare_id"] == r["bare_id"]
            and r["qualified"] == str(bool(qualified))
            and r["clipped"] == str(float(r["norm"]) > 1),
            "Inconsistent panel",
        )
        if name in CHECKED:
            c = checks[task, name]
            # The independent NumPy and Torch reductions can round differently.
            require(
                all(abs(float(c["original_" + k]) - a[k]) <= 4 * math.ulp(a[k]) for k in td.TIMES),
                "Changed precision target",
            )
            a["tight_change"] = max(abs(float(c["tight_" + k]) - a[k]) for k in td.TIMES)
            a.update({k: float(c[k]) for k in ("solver_max", "goal_max", "scaled_max")})
        for k in (
            "norm",
            "condition",
            "smallest",
            "residual",
            "grid_delta",
            "proposal_norm",
            "rank",
            "alpha",
            "train_rmse",
            "update_s",
            "fit_s",
            "feature_s",
            "adaptive_s",
        ):
            if r[k]:
                a[k] = float(r[k])
        require(all(0 <= v < math.inf for v in a.values()), "Invalid diagnostic")
        scores[task, name] = a | dict(qualified=bool(qualified), clipped=r["clipped"] == "True")
    timing = read(folder, "timing")
    require([r["method"] for r in timing] == ["weak", "grid", "project"], "Missing timing")
    return scores, timing


def panels(tasks):
    groups = {
        "all": tasks,
        "realizable": [x for x in tasks if "vortices" not in x],
        "misspecified": [x for x in tasks if "vortices" in x],
    }
    require(list(map(len, groups.values())) == [8, 6, 2], "Unknown physics")
    return groups | {x: [x] for x in tasks}


def contrasts(references):
    for c in ("empirical", "grid4", "grid8", *references):
        yield "weak", c
    yield "grid8", "grid4"
    for m, length in LENGTHS.items():
        for step in range(1, length + 1):
            yield f"{m}-{step}", m[3:] if m.startswith("gn_") else "weak"
    yield "project-4", "sample-4"
    yield "project-4", "line-4"
    yield "gn_weak-4", "project-4"
    yield from combinations(("gn_weak-4", "gn_empirical-4", "gn_drift-4"), 2)
    yield "gn_weak-4", "gn_drift-8"
    yield "gn_empirical-4", "gn_drift-8"


def interval(diff):
    """Axes are draw, physical task, error type. Positive favors the first method."""
    x = np.mean(diff, axis=1)
    n = len(x)
    require(n >= 2 and np.isfinite(x).all(), "Invalid paired differences")
    margin = t.ppf(0.975, n - 1) * x.std(axis=0, ddof=1) / math.sqrt(n)
    mean = x.mean(axis=0)
    return zip(mean, mean - margin, mean + margin, (x > 0).sum(0), (x == 0).sum(0), strict=True)


def summary(rows):
    values = dict(n=len(rows), qualified=sum(r["qualified"] for r in rows))
    if "norm" in rows[0]:
        values["clipped"] = sum(r["clipped"] for r in rows)
    for key in rows[0]:
        if key in METRICS or key.endswith("_s") or key == "train_rmse":
            values[key] = fmean(r[key] for r in rows)
        elif key in ("smallest", "rank"):
            values["min_" + key] = min(r[key] for r in rows)
        elif key == "alpha":
            values["rejected"] = sum(r[key] == 0 for r in rows)
            values["backtracked"] = sum(0 < r[key] < 1 for r in rows)
        elif key not in values:
            values["max_" + key] = max(r[key] for r in rows)
    return values


def run():
    cfg, prior, swaps = td.read()
    del swaps
    tasks = cfg["tasks"]
    keys = {
        (int(r["seed"]), r["task"]): r["data_train"]
        for r in read(OUT / (PARENT + "_scores"), "systems")
    }
    require(set(keys) == set(product(SEEDS, tasks)), "Missing bank")
    data, timing = {}, []
    for seed in SEEDS:
        a, times = validate(ROOT / str(seed), seed, {task: keys[seed, task] for task in tasks})
        data.update({(task, name, seed): r for (task, name), r in a.items()})
        timing.extend(dict(seed=seed, **r) for r in times)
    references = {}
    for (task, m, seed), r in prior.items():
        for prefix in ("", "adaptive_") if r["adaptive_short"] else ("",):
            name = prefix + m
            references[name] = "original" if not prefix else "adaptive"
            data[task, name, seed] = check_errors(r, prefix) | dict(qualified=r["eligible"])
    methods = {m: "endpoint" for m in STEPS.values()} | references
    require(len(data) == len(methods) * 192, "Overlapping method labels")
    means, paired = [], []
    pairs = tuple(contrasts(references))
    require(len(set(pairs)) == len(pairs), "Repeated contrasts")
    for group, subset in panels(tasks).items():
        matrix = {}
        for name, source in methods.items():
            rows = [data[k, name, s] for s, k in product(SEEDS, subset)]
            means.append(dict(panel=group, method=name, source=source) | summary(rows))
            matrix[name] = np.array([[r[m] for m in METRICS] for r in rows]).reshape(
                len(SEEDS), len(subset), -1
            )
        for a, b in pairs:
            delta = matrix[b] - matrix[a]
            for j, (metric, (effect, lo, hi, wins, ties)) in enumerate(
                zip(METRICS, interval(delta), strict=True)
            ):
                paired.append(
                    dict(
                        panel=group,
                        method=a,
                        control=b,
                        metric=metric,
                        n=len(SEEDS),
                        wins=wins,
                        ties=ties,
                        improvement=effect,
                        low=lo,
                        high=hi,
                        systems=len(SEEDS) * len(subset),
                        system_wins=(delta[:, :, j] > 0).sum(),
                        system_ties=(delta[:, :, j] == 0).sum(),
                    )
                )
    for name, rows in (("means", means), ("paired", paired), ("timing", timing)):
        write_csv(ROOT / f"{name}.csv", rows)
    print(len(methods), len(means), len(paired), len(timing))


if __name__ == "__main__":
    run()
