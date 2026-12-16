"""Joint comparisons of function bases, coupling constraints and numerical reliability."""

import json
import math
from itertools import product
from statistics import fmean

from curves import PANELS, SPLITS
from curves.models import CELLS, MODELS
from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.impact_summary import decision
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT, index
from velnorm import MODES, NEW

SEEDS = tuple(range(61101, 61133))
KEYS = tuple(
    prefix + k for k in SPLITS for prefix in ("", "response_", "power_", "zero_", "peak_")
) + ("consistency",)
METRICS = (
    "failed",
    "id",
    "response_id",
    "mixed",
    "response_mixed",
    "m24",
    "joint",
    "consistency",
    "margin",
)


def read(folder, seeds, models, target):
    path = OUT / folder
    report = path / "report"
    info = index(report)
    cfg = json.loads((report / "study.json").read_text())["config"]
    require(
        info["planned"] == info["attempts"] == info["complete"] + info["failures_reproduced"]
        and info["complete"] == info["replayed"]
        and info["max_abs"] == 0
        and tuple(cfg["seeds"]) == seeds
        and tuple(cfg["models"]) == models
        and cfg["tasks"] == ["curves_" + p for p in PANELS],
        "Unexpected trials or replay",
    )
    trials = dict(rows(report / "trials.csv"))
    scores = {k: {} for k in trials}

    def add(key, metric, split, value, failed):
        name = (
            split
            if metric == "rmse"
            else "consistency"
            if metric == "consistency"
            else f"{metric}_{split}"
        )
        require(
            failed == (trials[key]["status"] == "failed")
            and name not in scores[key]
            and math.isfinite(value)
            and (value <= 1 if metric == "response" else value >= 0),
            "Invalid score",
        )
        scores[key][name] = value

    for key, r in rows(report / "metrics.csv"):
        add(key, r["metric"], r["split"], float(r["value"]), False)
    for path0 in sorted(path.glob("replay-*.json")):
        for failure in json.loads(path0.read_text()).get("curves_failures", []):
            task, seed, model = failure["key"].split("/")
            for split, ms in failure["metrics"].items():
                for metric, v in ms.items():
                    add((task, model, int(seed)), metric, split, v, True)

    data, means = {}, []
    for panel, model in product(PANELS, models):
        law, level = panel.split("_")
        group = []
        for seed in seeds:
            key = "curves_" + panel, model, seed
            row, v = trials[key], scores[key]
            failed = row["status"] == "failed"
            short = v["id"] < 0.5 * v["zero_id"]
            active = v["response_id"] >= 0.1
            require(
                set(v) == set(KEYS)
                and row["attempt"] == "1"
                and (
                    failed
                    or (short == (row["id_ok"] == "True") and v["mixed"] == float(row["primary"]))
                ),
                "Incomplete pair",
            )
            for k in SPLITS:
                amp = (
                    ("mild" if level == "strong" else "strong")
                    if k in ("other", "joint")
                    else level
                )
                time = {"other": "id", "joint": "mixed", "fine": "mixed"}.get(k, k)
                y = v["zero_" + k], v["power_" + k]
                require(target.setdefault((seed, law, amp, time), y) == y, "Different targets")
            record = v | dict(
                failed=failed,
                short=short and not failed,
                active=active and not failed,
                eligible=short and active and not failed,
                margin=v["mixed"] - v["id"],
            )
            data[panel, model, seed] = record
            group.append(record)
        means.append(
            dict(panel=panel, model=model, n=len(seeds))
            | {k: sum(x[k] for x in group) for k in ("failed", "short", "active", "eligible")}
            | {k: fmean(x[k] for x in group) for k in KEYS}
        )
    write_csv(path / "means.csv", means)
    return data


def pairs():
    def name(mode, cell):
        return ("series" if mode == "full_free_base" else mode) + "_" + cell

    for mode in ("raw", "plane", *MODES):
        for cell in CELLS:
            if cell != "liquid":
                yield name(mode, "liquid"), name(mode, cell)
    for cell in CELLS:
        plane, series = name("plane", cell), name("series", cell)
        yield plane, name("raw", cell)
        yield plane, "full1"
        yield series, plane
        yield series, "full7"
        yield series, "local7"
        for mode in MODES:
            yield name(mode, cell), "cross7"
            for on, off in (("cross", "full"), ("cap", "free"), ("slow", "base")):
                if on in mode:
                    yield name(mode, cell), name(mode.replace(on, off), cell)
    for a, bs in (
        ("full7", ("full1", "static7")),
        ("cross7", ("full7", "cross1", "neural")),
        ("cross1", ("full1",)),
        ("gate7", ("cross7",)),
        ("local7", ("full7",)),
        ("neural", ("frozen",)),
    ):
        for b in bs:
            yield a, b


def compare(data, seeds=SEEDS):
    return matched(data, seeds, list(pairs()), METRICS, 7506)


def matched(data, seeds, roster, metrics, expected):
    require(len(set(map(frozenset, roster))) == len(roster), "Duplicate pair")
    tests, draws = [], []
    for panel, (k, c) in product(PANELS, roster):
        tag = dict(panel=panel, model=k, control=c)
        both = [(data[panel, k, s], data[panel, c, s]) for s in seeds]
        group = []
        for (left, right), seed in zip(both, seeds, strict=True):
            group.append(
                tag
                | dict(
                    seed=seed,
                    complete=not (left["failed"] or right["failed"]),
                    eligible=left["eligible"] and right["eligible"],
                )
                | {
                    m: left[m] - right[m] if m.startswith("response_") else right[m] - left[m]
                    for m in metrics
                }
            )
        draws.extend(group)
        for m in metrics:
            gate = "complete" if m in ("id", "response_id") else "eligible"
            n = len(seeds) if m == "failed" else sum(r[gate] for r in group)
            tests.append(
                tag
                | dict(
                    metric=m,
                    candidate=fmean(a[m] for a, _ in both),
                    baseline=fmean(b[m] for _, b in both),
                )
                | statistics([r[m] for r in group], n)
            )
    require(len(tests) == expected, "Changed test family")
    holm(tests)
    for r in tests:
        if r["metric"] == "failed":
            gain = r["benefit"]
            r["direction"] = (
                (1 if gain > 0 else -1) if abs(gain) >= 0.1 and r["p_holm"] <= 0.05 else 0
            )
        else:
            r["direction"] = decision(r)
        if r["metric"] == "mixed":
            primary = r["direction"]
        if r["metric"] == "margin":
            r["beyond_id"] = bool(primary and primary == r["direction"])
    return tests, draws


def collect(suffix, seeds):
    targets = {}
    return read("curves_" + suffix, seeds, MODELS, targets) | read(
        "velnorm_" + suffix, seeds, NEW, targets
    )


if __name__ == "__main__":
    collect("pilot", (61092,))
    for table, records in zip(
        ("contrasts", "contrast_seeds"), compare(collect("replication", SEEDS)), strict=True
    ):
        write_csv(OUT / "curves_replication" / (table + ".csv"), records)
        print(table, len(records))
