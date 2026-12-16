"""Evaluate the frozen architecture choices and the response interventions."""

import csv
import math
from itertools import combinations, product
from statistics import fmean

from chains import TASK_NAMES
from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.held_summary import plant
from scripts.orbit_contrasts import statistics
from scripts.response_rule import STUDIES, LAGS, choose
from scripts.sweep_audit import load, sources
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

import numpy as np

MODELS = (
    "swiglu",
    "gru",
    "power",
    "affine",
    "liquid",
    "liquid_const",
    "low_rank",
    "two_stage_both",
)
BOTH = ("swiglu", "liquid")
SELECTIONS = MODELS + ("fit_pair", "id_pair", "id_all")
METRICS = ("id", "longer", "margin", "ratio", "equal", "uneven", "one")
UTILITY = ("log", "longer", "margin")


def predictions():
    sources(load(OUT / "response_rule_references.json")["public"])
    hashes = {n: file_hash(ROOT / f"configs/{n}.json") for n in STUDIES}
    result = {}
    with (OUT / "response_predictions.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["task"], int(r["seed"])
            h = np.asarray([float(r[f"h{i}"]) for i in range(LAGS)])
            require(
                key not in result
                and choose(h) == r["choice"]
                and hashes[r["study"]] == r["config"],
                "Changed choice",
            )
            result[key] = r
    require(len(result) == 768, "Missing choices")
    return result


def select(block, policy):
    if policy in MODELS:
        return policy
    require(policy in SELECTIONS, "Unknown comparison")
    target = "last" if policy == "fit_pair" else "id"
    return min(MODELS if policy == "id_all" else BOTH, key=lambda m: block[m][target])


def assemble():
    predicted = predictions()
    data, decisions = {}, []
    for name in STUDIES:
        cfg, fits = plant(name)
        tasks = [t for t in cfg["tasks"] if not t.endswith("_visible")]
        last = {
            key: float(r["last_loss"])
            for key, r in rows(OUT / name / "report/trials.csv")
        }
        for t, s in product(tasks, cfg["seeds"]):
            p = predicted.pop((t, s))
            require(p["study"] == name, "Mixed studies")
            block = {m: fits[t, m, s] | dict(last=last[t, m, s]) for m in MODELS}
            for r in block.values():
                require(r["longer"] > 0 and math.isfinite(r["last"]), "Invalid score")
                r["log"] = math.log(r["longer"])
            a, b = (block[m] for m in BOTH)
            win = (
                a["longer"] - b["longer"] >= max(0.001, 0.1 * a["longer"])
                and a["margin"] - b["margin"] >= 0.001
            )
            choices = {k: select(block, k) for k in SELECTIONS[-3:]}
            decisions.append(
                p
                | dict(
                    win=int(win),
                    correct=int((p["choice"] == "liquid") == win),
                    qualified=int(a["passed"] and b["passed"]),
                    plain=a["longer"],
                    feedback=b["longer"],
                    **choices,
                )
            )
            data[t, s] = (
                block
                | {k: block[m] for k, m in choices.items()}
                | {"rule": block[p["choice"]]}
            )
    require(not predicted, "Missing observations")
    return data, decisions


def interaction_tasks():
    for start, key in ((0, "keep100"), (6, "keep100"), (12, "second")):
        group = TASK_NAMES[start : start + 6]
        (anchor,) = [t for t in group if t.endswith("_" + key)]
        for t in group:
            if t != anchor:
                yield anchor, t


def describe(row, lhs, rhs, passed):
    require(len(lhs) == len(rhs) == len(passed) == 32, "Wrong number of draws")
    result = dict(
        **row,
        model_mean=fmean(lhs),
        control_mean=fmean(rhs),
        **statistics(np.subtract(rhs, lhs), sum(passed)),
    )
    if row["metric"] == "log":
        result.update(
            model_geomean=math.exp(result["model_mean"]),
            control_geomean=math.exp(result["control_mean"]),
        )
    return result


def intervention(data, t, other, a, b, metric, seeds):
    sides = (t,) if not other else (t, other)

    def value(m, s):
        y = data[t, s][m][metric]
        return y - data[other, s][m][metric] if other else y

    passed = [
        all(data[k, s][m]["passed"] for k, m in product(sides, (a, b))) for s in seeds
    ]
    return describe(
        dict(
            group="interaction" if other else "task",
            task=t,
            other=other,
            model=a,
            control=b,
            metric=metric,
        ),
        [value(a, s) for s in seeds],
        [value(b, s) for s in seeds],
        passed,
    )


def policy(data, panel, tasks, seeds, comparison, metric):
    need = (
        MODELS
        if comparison == "id_all"
        else BOTH
        if comparison in SELECTIONS[-3:]
        else ("rule", comparison)
    )
    passed = [
        all(data[t, s][m]["passed"] for t, m in product(tasks, need)) for s in seeds
    ]

    def means(label):
        return [fmean(data[t, s][label][metric] for t in tasks) for s in seeds]

    return describe(
        dict(
            group="policy",
            task=panel,
            other="",
            model="rule",
            control=comparison,
            metric=metric,
        ),
        means("rule"),
        means(comparison),
        passed,
    )


def direction(r):
    if r["qualified"] != 32 or r["p_holm"] > 0.05:
        return 0
    favorable = r["benefit"] > 0
    sign = 1 if favorable else -1
    votes = r["wins"] if favorable else 32 - r["wins"] - r["ties"]
    if votes <= 16 or sign * r["low" if favorable else "high"] <= 0:
        return 0
    normalized = r["metric"] == "ratio"
    if r["group"] == "interaction":
        threshold = 0.01 if normalized else 0.005
    elif r["metric"] == "log":
        threshold = -math.log(0.9)
    else:
        worse = r["control_mean" if favorable else "model_mean"]
        threshold = max(0.005 if normalized else 0.001, 0.1 * abs(worse))
    return sign if abs(r["benefit"]) >= threshold else 0


def evaluate(data, decisions):
    schedule = sorted({t for t, s in data if t.startswith("schedule_")})
    require(len(schedule) == 6 and len(data) == 768, "Incorrect allocation")
    chain = tuple(sorted(s for t, s in data if t == TASK_NAMES[0]))
    panels = {
        "schedule": schedule,
        "chain": TASK_NAMES,
        "mixtures": TASK_NAMES[:12],
        "new_law": TASK_NAMES[12:],
    }
    table, counts = [], []
    for name, tasks in panels.items():
        seeds = sorted(s for t, s in data if t == tasks[0])
        for comparator, metric in product(SELECTIONS, UTILITY):
            table.append(policy(data, name, tasks, seeds, comparator, metric))
        group = [r for r in decisions if r["task"] in tasks]
        for label in (name, *tasks):
            part = group if label == name else [r for r in group if r["task"] == label]
            n = len(part)
            require(n == (len(tasks) if label == name else 1) * 32, "Lost decision")
            cm = {
                (i, j): sum(
                    (r["choice"] == "liquid") == i and r["win"] == j for r in part
                )
                for i, j in product((0, 1), repeat=2)
            }
            tn, fn, fp, tp = [cm[i, j] for i, j in product((0, 1), repeat=2)]
            counts.append(
                dict(
                    panel=name,
                    task=label,
                    n=n,
                    qualified=sum(r["qualified"] for r in part),
                    true_positive=tp,
                    false_positive=fp,
                    true_negative=tn,
                    false_negative=fn,
                    accuracy=(tp + tn) / n,
                    precision=tp / (tp + fp) if tp + fp else "",
                    sensitivity=tp / (tp + fn) if tp + fn else "",
                    specificity=tn / (tn + fp) if tn + fp else "",
                )
            )
    for task, pair, k in product(TASK_NAMES, combinations(MODELS, 2), METRICS):
        table.append(intervention(data, task, "", *pair, k, chain))
    for pair, m, k in product(
        interaction_tasks(), [m for m in MODELS if m != "liquid"], METRICS[:5]
    ):
        table.append(intervention(data, *pair, "liquid", m, k, chain))
    require(len(table) == 4185, "Changed response test family")
    holm(table)
    for r in table:
        r["direction"] = direction(r)
    return table, counts


if __name__ == "__main__":
    data, decisions = assemble()
    table, counts = evaluate(data, decisions)
    write_csv(OUT / "response_decisions.csv", decisions)
    write_csv(OUT / "response_confusion.csv", counts)
    write_csv(OUT / "response_contrasts.csv", table)
    print(len(table), sum(r["direction"] != 0 for r in table))
