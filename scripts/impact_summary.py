"""Matched changes to architecture and training design with a command response requirement."""

import json
import math
from itertools import combinations, product
from statistics import fmean

from harness.storage import require
from impact import DESIGNS, PANELS, SPLITS, m
from impact.models import CELLS, MODES, MODELS
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT, index

SEEDS = tuple(range(60101, 60133))
KEYS = tuple(
    prefix + k
    for k in SPLITS
    for prefix in ("", "response_", "power_", "sensitivity_", "zero_", "peak_")
) + ("consistency",)
METRICS = ("id", "response_id", "mixed", "response_mixed", "m32", "joint", "consistency", "margin")


def read(folder, seeds):
    report = OUT / folder / "report"
    info = index(report)
    cfg = json.loads((report / "study.json").read_text())["config"]
    require(
        info["planned"] == info["complete"] == info["replayed"]
        and info["max_abs"] == 0
        and tuple(cfg["seeds"]) == seeds
        and tuple(cfg["models"]) == MODELS
        and cfg["tasks"] == ["impact_" + p for p in PANELS],
        "Unexpected study or replay",
    )
    trials = dict(rows(report / "trials.csv"))
    parsed = {k: {} for k in trials}
    for key, v in rows(report / "metrics.csv"):
        metric, split = v["metric"], v["split"]
        name = (
            split
            if metric == "rmse"
            else "consistency"
            if metric == "consistency"
            else f"{metric}_{split}"
        )
        value = float(v["value"])
        require(
            name not in parsed[key]
            and math.isfinite(value)
            and (value <= 1 if metric == "response" else value >= 0),
            "Invalid score",
        )
        parsed[key][name] = value
    data, means = {}, []
    target = {}
    for panel, model in product(PANELS, MODELS):
        group = []
        amp, design = panel.split("_")
        for seed in seeds:
            key = "impact_" + panel, model, seed
            row, val = trials[key], parsed[key]
            short = val["id"] < 0.5 * val["zero_id"]
            active = val["response_id"] >= 0.1
            require(
                row["attempt"] == "1"
                and row["status"] == "ok"
                and short == (row["id_ok"] == "True")
                and val["mixed"] == float(row["primary"])
                and set(val) == set(KEYS),
                "Incomplete pair",
            )
            for k in SPLITS:
                law = ("strong" if amp == "mild" else "mild") if k in ("other", "joint") else amp
                time = {"other": "id", "joint": "mixed", "fine": "mixed"}.get(k, k)
                tt = seed, law, time
                y = val["zero_" + k], val["power_" + k]
                require(target.setdefault(tt, y) == y, "Unmatched test responses")
            record = val | dict(short=short, active=active, eligible=short and active)
            data[amp, design, model, seed] = record
            group.append(record)
        means.append(
            dict(panel=amp, design=design, model=model, n=len(seeds))
            | {k: sum(x[k] for x in group) for k in ("short", "active", "eligible")}
            | {k: fmean(x[k] for x in group) for k in KEYS}
        )
    write_csv(OUT / folder / "means.csv", means)
    return data


def pairs():
    for v in MODES:
        for c in CELLS:
            if c != "liquid":
                yield f"{v}_liquid", f"{v}_{c}"
    for c in CELLS:
        for v, u in zip(MODES[1:], MODES[:-1], strict=True):
            yield f"{v}_{c}", f"{u}_{c}"
        for v in ("live", "fixed"):
            yield f"{v}_{c}", "table_" + v
    yield "table_live", "table_fixed"
    yield "table_live", "tied"


def comparisons():
    for a in m.AMPLITUDES:
        for design, (k, c) in product(DESIGNS, pairs()):
            yield a, design, k, design, c
        for (older, newer), k in product(combinations(DESIGNS, 2), MODELS):
            yield a, newer, k, older, k


def decision(row):
    gain, metric = row["benefit"], row["metric"]
    n = row["n"]
    wins = row["wins"] if gain > 0 else n - row["wins"] - row["ties"]
    threshold = 0.01 if metric.startswith("response_") else 0.001
    if metric not in ("response_id", "response_mixed", "margin"):
        threshold = max(threshold, 0.1 * max(row["candidate"], row["baseline"]))
    ok = (
        row["qualified"] == n
        and wins > n / 2
        and abs(gain) >= threshold
        and row["p_holm"] <= 0.05
        and (row["low"] > 0 if gain > 0 else row["high"] < 0)
    )
    return (1 if gain > 0 else -1) if ok else 0


def compare(data, seeds=SEEDS):
    tests, draws = [], []
    choices = list(comparisons())
    require(len(set(choices)) == len(choices) == 450, "Changed comparisons")
    for a, design, k, base, c in choices:
        tag = dict(panel=a, design=design, model=k, control_design=base, control=c)
        pairs0 = [(data[a, design, k, s], data[a, base, c, s]) for s in seeds]
        group = []
        for (left, right), seed in zip(pairs0, seeds, strict=True):
            diff = {
                key: (left[key] - right[key])
                if key.startswith("response_")
                else (right[key] - left[key])
                for key in METRICS[:-1]
            }
            group.append(
                tag
                | dict(
                    seed=seed,
                    eligible=left["eligible"] and right["eligible"],
                    margin=diff["mixed"] - diff["id"],
                )
                | diff
            )
        draws.extend(group)
        for metric in METRICS:
            good = (
                len(seeds) if metric in ("id", "response_id") else sum(d["eligible"] for d in group)
            )
            means = [
                fmean(
                    (pair[i][metric] if metric != "margin" else pair[i]["mixed"] - pair[i]["id"])
                    for pair in pairs0
                )
                for i in (0, 1)
            ]
            tests.append(
                tag
                | dict(metric=metric, candidate=means[0], baseline=means[1])
                | statistics([d[metric] for d in group], good)
            )
    holm(tests)
    for r in tests:
        r["direction"] = decision(r)
        if r["metric"] == "mixed":
            primary = r["direction"]
        if r["metric"] == "margin":
            r["beyond_id"] = bool(primary and primary == r["direction"])
    return tests, draws


if __name__ == "__main__":
    read("impact_pilot", (60091,))
    name = "impact_replication"
    for table, records in zip(
        ("contrasts", "contrast_seeds"), compare(read(name, SEEDS)), strict=True
    ):
        write_csv(OUT / name / (table + ".csv"), records)
        print(table, len(records))
