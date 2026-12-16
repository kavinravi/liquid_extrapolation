"""Join each registered magnetic decision and report descriptive errors and costs."""

from collections import defaultdict
import csv
from itertools import product
from statistics import fmean, geometric_mean, median

from harness.storage import require
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.flux_contrasts import (
    BANDS,
    COHORTS,
    FIXED,
    MATERIALS,
    METRICS,
    OUT,
    RISK,
    RMS,
    SEEDS,
    TASKS,
)
from scripts.flux_regions import ROSTER

OUTCOMES = {"trajectory": RMS[:2], "return": RMS[2:4], "direction": RISK}
MEASURES = (*METRICS, "id_rmse")


def decisions(data):
    pairs = defaultdict(dict)
    for r in data:
        a, b = r["model"], r["control"]
        x = pairs[a, b, r["band"]]
        key = r["metric"]
        require(key not in x and key in METRICS, "Unexpected comparison")
        x[key] = int(r["direction"])
    for (a, b, band), x in pairs.items():
        d = dict(model=a, control=b, band=band)
        require(len(x) == len(METRICS), "Incomplete magnetic pair")
        for group, keys in OUTCOMES.items():
            v = {x[k] for k in keys}
            d[group] = v.pop() if len(v) == 1 else 0
        yield d | x


def load(name):
    with (OUT / (name + ".csv")).open() as f:
        yield from csv.DictReader(f)


def aggregate():
    records = defaultdict(list)
    for cohort in COHORTS:
        trials = dict(rows(OUT / cohort / "report/trials.csv"))
        for key, r in rows(OUT / cohort / "fits.csv"):
            t, arm, s = key
            h = trials[key]
            require(
                h["status"] == "ok" and h["ms"] == r["ms"] and s in SEEDS,
                "Mismatched timings",
            )
            records[t, arm].append(h | r)
    for r in load("flux_control_decisions"):
        arm = "control_" + r["model"]
        if arm in FIXED:
            records[r["task"], arm].append(r)
    for r in load("flux_profiles"):
        if float(r["ticks"]) == 32 and float(r["penalty"]) == 0.0001:
            r["loop_terminal"] = float(r["terminal_am"]) / float(r["scale"])
            records[r["task"], "basis_" + r["feedback"]].append(r)
    require(set(records) == set(product(TASKS, (*ROSTER, *FIXED))), "Unexpected models")
    for band, arm in product(BANDS, (*ROSTER, *FIXED)):
        group = []
        trained = arm in ROSTER
        for m in MATERIALS:
            rr = records[f"flux_{band}_{m.lower()}", arm]
            require(
                (len(rr) == len(SEEDS) and {int(r["seed"]) for r in rr} == set(SEEDS))
                if trained
                else len(rr) == 1,
                "Changed observations",
            )
            group.extend(rr)
        result = dict(
            band=band,
            model=arm,
            passed=sum(int(r["passed"]) for r in group),
            total=len(group),
        )
        for k in MEASURES:
            average = fmean if k in RISK else geometric_mean
            result[k] = average(float(r[k]) for r in group)
        for k in (
            "coarse_short_rmse",
            "coarse_drift_am",
            "loop_drift_am",
            "params",
            "forward_flops",
            "train_s",
            "ms",
            "train_peak_bytes",
            "peak_bytes",
        ):
            stat = geometric_mean if k == "coarse_short_rmse" else median
            result[k] = stat(float(r[k]) for r in group) if trained else None
        yield result


if __name__ == "__main__":
    outcome = list(decisions(load("flux_contrasts")))
    require(len(outcome) == 1692, "Incomplete family")
    write_csv(OUT / "flux_outcomes.csv", outcome)
    write_csv(OUT / "flux_performance.csv", list(aggregate()))
    for k in OUTCOMES:
        print(k, sum(abs(r[k]) for r in outcome), "of", len(outcome))
