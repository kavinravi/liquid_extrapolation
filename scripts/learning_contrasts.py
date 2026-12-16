"""Compare zero-shot choices for the same recorded LCBench runs."""

import csv
import json
from itertools import combinations, product
import math
import re

import numpy as np

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.early_controls import BLOCKS, SEEDS
from scripts.learning_data import ARCHIVE, DATASETS
from scripts.learning_transfer import PANELS, METRICS, INIT, NUMERIC, FIXED, SOURCES
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

LEVELS = ("n", "flip", "stable", "level_ties", "target_ties", "absolute")
SCORED = ("error", "loss")


def verified(out, module, study, sources):
    n = module + "_" + study[-1]
    r = json.loads((out / (n + "_receipt.json")).read_text())
    table = out / (n + "_scores.csv")
    plan = json.loads((out / study / "plan.json").read_text())
    training = plan["config"]
    require(
        module == "learning"
        and sources == SOURCES
        and r["study"] == plan["identity"]
        and r["sources"]
        == {k + ".py": file_hash(ROOT / "scripts" / (k + ".py")) for k in sources}
        and r["scores"] == file_hash(table)
        and r["archive"] == ARCHIVE
        and re.fullmatch("[a-f0-9]{64}", r["data"])
        and list(BLOCKS[study]) == training["seeds"]
        and training["tasks"] == ["early_test"],
        "Changed source or signs",
    )
    with (out / study / "report/trials.csv").open() as f:
        fits = {(int(row["seed"]), row["model"]): row for row in csv.DictReader(f)}
    models = (*training["models"], *("init_" + k for k in INIT), *NUMERIC)
    expected = set(product(BLOCKS[study], models)) | set(product([0], FIXED))
    found = {}
    for entry in r["runs"]:
        key = seed, m = entry["seed"], entry["model"]
        require(
            key in expected
            and key not in found
            and math.isfinite(entry["seconds"])
            and entry["seconds"] > 0
            and re.fullmatch("[a-f0-9]{64}", entry["file"]),
            "Invalid trial",
        )
        if m in FIXED + NUMERIC:
            require(
                entry["passed"] == 1 and not (entry["trial"] or entry["weights"]),
                "Incorrect control",
            )
        else:
            original = fits[seed, m.removeprefix("init_")]
            require(
                entry["trial"] == original["trial"]
                and original["status"] == "ok"
                and original["study_id"] == plan["identity"]
                and entry["passed"] == int(original["id_ok"] == "True")
                and (
                    entry["weights"] == ""
                    if m.startswith("init_")
                    else re.fullmatch("[a-f0-9]{64}", entry["weights"])
                ),
                "Wrong weights",
            )
        found[key] = entry["passed"]
    require(found.keys() == expected, "Incomplete roster")
    with table.open() as f:
        for row in csv.DictReader(f):
            yield row | dict(passed=found[int(row["seed"]), row["model"]])


def collect():
    data = {}
    names = {}
    truth = {}
    datasets = set()
    raw = None
    for study in BLOCKS:
        receipt = json.loads((OUT / f"learning_{study[-1]}_receipt.json").read_text())
        require(raw in (None, receipt["data"]), "Mismatched decisions")
        raw = receipt["data"]
        observed = set()
        for row in verified(OUT, "learning", study, SOURCES):
            s, net, rule = int(row["seed"]), row["model"], row["rule"]
            m = ("direct_" if rule == "direct" else "") + net
            g, t = row["panel"], row["dataset"]
            key = g, t, m, s
            require(
                key not in observed
                and (m in FIXED or key not in data)
                and (
                    rule == "score"
                    if net in FIXED + NUMERIC
                    else rule in ("project", "direct")
                )
                and g in PANELS,
                "Unexpected duplicate or rule",
            )
            observed.add(key)
            datasets.add(t)
            names.setdefault(m, None)
            y = tuple(float(row[k]) for k in LEVELS)
            n, flip, stable, early, late, total = y
            values = {k: float(row[k]) for k in METRICS}
            require(
                truth.setdefault((g, t), y) == y
                and n > 0
                and n <= 1000
                and all(0 <= x <= n and x.is_integer() for x in y[:-1])
                and 0 <= total <= 100 * n
                and flip + stable + max(early, late) <= n
                and all(
                    0 <= v <= (total + 1e-9 if k == "loss" else n)
                    for k, v in values.items()
                )
                and values["flip_miss"] <= flip
                and values["stable_miss"] <= stable
                and values["flip_miss"] + values["stable_miss"] <= values["error"]
                and (g != "close" or early == 0),
                "Invalid task totals",
            )
            d = values | dict(passed=row["passed"])
            require(data.setdefault(key, d) == d, "Fixed method changed")
        require(
            len(observed) == (16 * ((16 + 4) * 2 + 2) + 5) * DATASETS * len(PANELS),
            "Incomplete receipt",
        )
    tasks = sorted(datasets)
    require(
        len(tasks) == DATASETS
        and len(names) == 47
        and sum(truth["close", t][0] for t in tasks) == 4698,
        "Unexpected panel size",
    )
    for t in tasks:
        require(truth["all", t][0] == 1000, "Incomplete task")
        np.testing.assert_allclose(
            truth["all", t],
            np.add(truth["close", t], truth["rest", t]),
            atol=1e-9,
            rtol=0,
        )
    return data, names, truth, tasks


def group(data, names, truth, tasks):
    values = {}
    for g, m in product(PANELS, names):
        cases = [
            [data[g, t, m, 0 if m in FIXED else seed] for t in tasks] for seed in SEEDS
        ]
        counts = np.array([truth[g, t][0] for t in tasks])
        summary = {
            k: np.array([[row[k] for row in rows] for rows in cases]) / counts
            for k in METRICS
        }
        passed = np.array([[row["passed"] for row in rows] for rows in cases])
        require(np.all(passed == passed[:, :1]), "Varied qualification")
        values[g, m] = summary | dict(passed=passed[:, 0])
    return values


def comparison(g, a, b, k, x, y, ok):
    delta = y - x
    by_task = delta.mean(axis=0)
    omitted = (by_task.sum() - by_task) / (len(by_task) - 1)
    return dict(
        panel=g,
        model=a,
        control=b,
        metric=k,
        target=x.mean(),
        reference=y.mean(),
        datasets=len(by_task),
        better=int((by_task > 0).sum()),
        worse=int((by_task < 0).sum()),
        loo_min=omitted.min(),
        loo_max=omitted.max(),
        **statistics(delta.mean(axis=1), int(ok.sum())),
    )


def direction(r):
    if r["qualified"] != r["n"] or r["p_holm"] > 0.05:
        return 0
    sign = 1 if r["benefit"] > 0 else -1
    margin = 0.02 if r["metric"] == "error" else 0.05
    if r["panel"] != "interaction":
        margin = max(margin, 0.05 * max(r["target"], r["reference"]))
    votes = r["wins"] if sign == 1 else r["n"] - r["ties"] - r["wins"]
    if votes <= r["n"] // 2 or abs(r["benefit"]) < margin:
        return 0
    if sign > 0:
        return int(r["better"] >= 23 and min(r["loo_min"], r["low"]) > 0)
    return -int(r["worse"] >= 23 and max(r["loo_max"], r["high"]) < 0)


def summarize(values, names, truth, tasks):
    means, by_task, tests = [], [], []
    counts = {g: np.array([truth[g, t][0] for t in tasks]) for g in PANELS}
    for g in PANELS:
        for m in names:
            v = values[g, m]
            guard = {}
            for k in SCORED:
                guarded = (
                    values["close", m][k] * counts["close"]
                    + values["rest", "hold"][k] * counts["rest"]
                ) / counts["all"]
                guard["guarded_" + k] = guarded.mean()
            denom = counts[g].sum()

            def conditional(k, index):
                n = sum(truth[g, t][index] for t in tasks)
                return (v[k] * counts[g]).sum(1).mean() / n if n else ""

            means.append(
                dict(
                    panel=g,
                    model=m,
                    passed=int(v["passed"].sum()),
                    **{k: v[k].mean() for k in ("error", "loss", "changed", "ties")},
                    **guard,
                    flip_error=conditional("flip_miss", 1),
                    stable_error=conditional("stable_miss", 2),
                    pool_error=(v["error"] * counts[g]).sum(1).mean() / denom,
                )
            )
            for i, t in enumerate(tasks):
                by_task.append(
                    dict(
                        panel=g,
                        dataset=t,
                        model=m,
                        **dict(zip(LEVELS, truth[g, t], strict=True)),
                        **{k: v[k][:, i].mean() for k in METRICS},
                    )
                )
        for a, b in combinations(names, 2):
            if a in FIXED and b in FIXED:
                continue
            x, y = values[g, a], values[g, b]
            for k in SCORED:
                tests.append(
                    comparison(g, a, b, k, x[k], y[k], x["passed"] * y["passed"])
                )
    for m, k in product(names, SCORED):
        if m not in FIXED:
            change = [values[g, m][k] - values[g, "hold"][k] for g in ("close", "rest")]
            tests.append(
                comparison(
                    "interaction", m, "hold", k, *change, values["close", m]["passed"]
                )
            )
    require(len(tests) == 6510, "Changed test family")
    holm(tests)
    for r in tests:
        r["direction"] = direction(r)
    return means, by_task, tests


def main():
    data, names, truth, tasks = collect()
    means, by_task, tests = summarize(
        group(data, names, truth, tasks), names, truth, tasks
    )
    write_csv(OUT / "learning_means.csv", means)
    write_csv(OUT / "learning_tasks.csv", by_task)
    write_csv(OUT / "learning_contrasts.csv", tests)
    print(len(tests), "tests", sum(abs(t["direction"]) for t in tests), "decisions")


if __name__ == "__main__":
    main()
