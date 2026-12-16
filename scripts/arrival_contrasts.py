"""Prespecified changes in the action comparisons across paired sensors."""

import json
from itertools import combinations, product

import numpy as np

from harness.storage import require
from scripts import frozen
from scripts.arrival_transfer import (
    FIXED,
    GRIDS,
    ONSET,
    SENSORS,
    SHAPES,
    SIGNS,
    SOURCES,
)
from scripts.commission_contrasts import SCORES, SEEDS, direction
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT

BASE = "ridge_swiglu"
GRAFT = "ridge_two_stage_both"
PANELS = {i: (i,) for i in SENSORS} | {
    ("all", k, s): tuple((h, k, s) for h in SHAPES) for k, s in product(ONSET, SIGNS)
}
PAIR = (
    "short_regret",
    "longer_regret",
    "delta_regret",
    "longer_peak",
    "delta_peak",
    "longer_rmse",
    "delta_rmse",
    "longer_outside",
)
FLOORS = {
    "regret": "blind",
    "peak": "peak_blind",
    "rmse": "floor",
    "outside": "blind_outside",
}
REFS = (("fast", "average"), ("immediate", "average"), ("delayed", "difference"))


def collect(methods):
    data, seen = {}, {}
    by_name = {"_".join(k): k for k in SENSORS}
    for study, seeds in frozen.BLOCKS.items():
        for r in frozen.verified(OUT, "arrival", study, SOURCES):
            case, model, ctrl = int(r["case_seed"]), r["model"], r["control"]
            m = model if ctrl == "net" else ctrl
            sensor, grid = by_name[r["sensor"]], r["grid"]
            key = m, case, sensor, grid
            require(
                case in seeds
                and grid in GRIDS
                and key not in data
                and (
                    m in methods and case == int(r["seed"])
                    if ctrl == "net"
                    else m in FIXED and model == "reference" and int(r["seed"]) == 0
                ),
                "Unmatched response",
            )
            val = {k: float(r[k]) for k in (*SCORES, "clean", "peak", "peak_blind")}
            require(
                all(0 <= v < np.inf for v in val.values())
                and val["outside"] <= val["missed"] <= 1
                and val["blind"] <= val["random"] + 1e-12
                and max(val["peak"], val["peak_blind"], val["regret"], val["tied"])
                <= 1 + 1e-12
                and val["attainable"] <= val["absolute"] + 1e-12,
                "Invalid action loss",
            )
            for k in (
                *FLOORS.values(),
                "zero",
                "clean",
                "spread",
                "span",
                "random",
                "attainable",
                "tied",
            ):
                ref = case, sensor, grid if k != "clean" else "both", k
                require(
                    seen.setdefault(ref, val[k]) == val[k], "Different ground truth"
                )
            data[key] = dict(passed=int(r["passed"]), **val)
    require(
        set(data) == set(product([*methods, *FIXED], SEEDS, SENSORS, GRIDS)),
        "Missing score",
    )
    return data


def grouped(data, m, sensors):
    out = {}
    for grid in GRIDS:
        rows = [[data[m, i, sensor, grid] for i in SEEDS] for sensor in sensors]
        for k in rows[0][0]:
            a = np.asarray([[r[k] for r in row] for row in rows])
            if k == "passed":
                require(np.all(a == out.setdefault("passed", a[0])), "Varying gate")
            else:
                out[grid + "_" + k] = a.mean(0)
    for k in ("regret", "peak", "rmse"):
        out["delta_" + k] = out["longer_" + k] - out["short_" + k]
    return out


def cases(methods):
    for a, b in combinations(methods, 2):
        if BASE in (a, b) or GRAFT in (a, b):
            for k in PAIR:
                yield a, b, k, k
    for m in methods:
        for k, ref in (*FLOORS.items(), ("regret", "swapped")):
            yield m, m, "longer_" + k, "longer_" + ref


def interaction(a, b, m, metric):
    """Difference of two gaps. Return both values so a reader can recover the direction."""
    if metric.startswith("delta_"):
        return tuple(t[m][metric] - t[BASE][metric] for t in (a, b))
    k = metric.removeprefix("excess_")
    return tuple(t[m]["longer_" + k] - t[m]["longer_" + FLOORS[k]] for t in (a, b))


def result(panel, other, a, b, k, ref, x, y, n):
    return dict(
        panel="_".join(panel),
        comparison_panel="_".join(other),
        model=a,
        control=b,
        metric=k,
        ref=ref,
        target=x.mean(),
        reference=y.mean(),
        **statistics(y - x, n),
    )


def classify(r):
    if r["panel"] == r["comparison_panel"]:
        return direction(r | dict(metric=r["metric"].replace("_peak", "_regret")))
    if r["qualified"] != r["n"] or r["p_holm"] > 0.05:
        return 0
    if r["wins"] > r["n"] / 2 and r["benefit"] >= 0.005 and r["low"] > 0:
        return 1
    if r["wins"] + r["ties"] < r["n"] / 2 and r["benefit"] <= -0.005 and r["high"] < 0:
        return -1
    return 0


def summarize(data, names):
    groups = {
        p: {m: grouped(data, m, sensors) for m in names}
        for p, sensors in PANELS.items()
    }
    tests = list(cases(names))
    require(len(tests) == len(set(tests)) == 690, "Wrong pair list")
    means, comparisons = [], []
    for p, t in groups.items():
        for m, v in t.items():
            means.append(
                dict(
                    panel="_".join(p),
                    model=m,
                    passed=int(v["passed"].sum()),
                    **{k: x.mean() for k, x in v.items() if k != "passed"},
                )
            )
        for a, b, k, r in tests:
            n = int((t[a]["passed"] * t[b]["passed"]).sum())
            comparisons.append(result(p, p, a, b, k, r, t[a][k], t[b][r], n))
    for shape, other in product((*SHAPES, "all"), REFS):
        p, q = (shape, "delayed", "average"), (shape, *other)
        a, b = groups[p], groups[q]
        for m, k in product(
            names, ("delta_regret", "delta_peak", "excess_regret", "excess_peak")
        ):
            ref = BASE if k.startswith("delta_") else m
            if ref != m or not k.startswith("delta_"):
                x, y = interaction(a, b, m, k)
                n = int(
                    (
                        a[m]["passed"]
                        * b[m]["passed"]
                        * a[ref]["passed"]
                        * b[ref]["passed"]
                    ).sum()
                )
                comparisons.append(result(p, q, m, ref, k, k, x, y, n))
    require(len(comparisons) == 18168, "Wrong family")
    holm(comparisons)
    for r in comparisons:
        r["direction"] = classify(r)
    return means, comparisons


def main():
    methods = frozen.methods(
        json.loads((OUT.parent.parent / "configs/commission_a.json").read_text())[
            "models"
        ]
    )
    means, comparisons = summarize(collect(methods), [*methods, *FIXED])
    write_csv(OUT / "arrival_means.csv", means)
    write_csv(OUT / "arrival_contrasts.csv", comparisons)
    print(
        len(comparisons),
        "tests",
        sum(abs(r["direction"]) for r in comparisons),
        "decisions",
    )


if __name__ == "__main__":
    main()
