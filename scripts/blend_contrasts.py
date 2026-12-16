"""Test the prespecified calibration and linear readout hypotheses on all 32 draws."""

import math
from itertools import combinations, product
from statistics import fmean

from blends import GRIDS, READOUTS
from contexts import KINDS
from harness.storage import require
from scripts.blend_controls import CONTROL
from scripts.compare import holm, write_csv
from scripts.context_summary import measures, METRICS
from scripts.exposure_contrasts import rows
from scripts.held_summary import read
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT

BLOCKS = {"blend_a": range(84168, 84184), "blend_b": range(84220, 84236)}
SEEDS = tuple(s for seq in BLOCKS.values() for s in seq)
TASKS = tuple("blend_" + k for k in KINDS)
FLOORS = ("longer", "mean", "difference", "rates")
CHANGES = (
    "margin",
    "rate_change",
    "grid",
    "mean_change",
    "difference_change",
    "gain_change",
)
TESTS = tuple(k + "_rmse" for k in GRIDS) + CHANGES


def verify(r, method):
    measures(r, method.startswith("blind_"), GRIDS)
    for k in GRIDS:
        r[k + "_relative"] = r[k + "_rmse"] / r[k + "_zero"]
    r["rate_change"] = r["rates_rmse"] - r["longer_rmse"]
    avg = (r["longer_relative"] + r["second_relative"]) / 2
    for k in READOUTS:
        r[k + "_change"] = r[k + "_relative"] - (
            r["longer_relative"] if k == "gain" else avg
        )
        require(
            0 <= r[k + "_defect"] <= r[k + "_max_defect"] + 1e-10,
            "Invalid mixture residual",
        )
    if method.startswith("ridge_") or method in ("moments", "filters"):
        require(
            max(r[k + "_max_defect"] for k in READOUTS) < 5e-4,
            "Lost calibration linearity",
        )
        require(
            math.isclose(
                r["gain_rmse"], 3 * r["longer_rmse"], rel_tol=2e-5, abs_tol=2e-6
            ),
            "Gain error changed",
        )
        require(
            math.isclose(
                r["mean_rmse"] ** 2 + r["difference_rmse"] ** 2,
                (r["longer_rmse"] ** 2 + r["second_rmse"] ** 2) / 2,
                rel_tol=3e-5,
                abs_tol=1e-7,
            ),
            "Broken parallelogram identity",
        )


def panel(name):
    fields = {(grid, k): grid + "_" + k for grid, k in product(GRIDS, METRICS)}
    fields.update(
        {(g, k): g + "_" + k for g, k in product(READOUTS, ("defect", "max_defect"))}
    )
    cfg, data = read(name, fields)
    require(
        tuple(cfg["seeds"]) == tuple(BLOCKS[name])
        and tuple(cfg["tasks"]) == TASKS
        and len(cfg["models"]) == 24,
        "Wrong cohort",
    )
    for key, raw in rows(OUT / (name + "_controls.csv")):
        require(key not in data and key[1] in CONTROL, "Unexpected duplicate")
        task, model, seed = key
        v = {k: float(raw[k]) for k in fields.values()}
        data[key] = dict(
            task=task,
            seed=seed,
            model=model,
            passed=int(v["id_rmse"] < 0.5 * v["id_zero"]),
            **v,
        )
    arms = tuple(cfg["models"]) + CONTROL
    require(
        set(data) == set(product(TASKS, arms, BLOCKS[name])), "Incomplete blend grid"
    )
    checks = {}
    for (t, m, s), r in data.items():
        verify(r, m)
        for g, k in product(GRIDS, ("floor", "zero")):
            v = r[g + "_" + k]
            require(checks.setdefault((t, s, g, k), v) == v, "Unmatched device bank")
    return cfg, data


def hypotheses(methods):
    for a, b in combinations(methods, 2):
        for metric in TESTS:
            yield a, b, metric
    for a, k in product(methods, FLOORS):
        yield a, "floor", k + "_rmse"


def contrast(t, a, b, k, data):
    x = [data[t, a, s] for s in SEEDS]
    y = [data[t, b, s] for s in SEEDS] if b != "floor" else x
    ref = k.removesuffix("rmse") + "floor" if b == "floor" else k
    values = [right[ref] - left[k] for left, right in zip(x, y, strict=True)]
    qualified = sum(
        left["passed"] and right["passed"] for left, right in zip(x, y, strict=True)
    )
    return dict(
        task=t,
        model=a,
        control=b,
        metric=k,
        target=fmean(r[k] for r in x),
        reference=fmean(r[ref] for r in y),
        **statistics(values, qualified),
    )


def decision(r):
    if r["qualified"] != len(SEEDS) or r["p_holm"] > 0.05:
        return 0
    plus = r["benefit"] > 0
    sign = 1 if plus else -1
    worse = r["reference" if plus else "target"]
    votes = r["wins"] if plus else r["n"] - r["ties"] - r["wins"]
    floor = 0.01 if r["metric"] in CHANGES[-3:] else 0.002
    if (
        votes <= len(SEEDS) // 2
        or sign * r["low" if plus else "high"] <= 0
        or abs(r["benefit"]) < max(floor, 0.1 * abs(worse))
    ):
        return 0
    return sign


def main():
    (ca, a), (cb, b) = map(panel, BLOCKS)
    require(ca | {"seeds": cb["seeds"]} == cb, "Changed design across cohorts")
    data = a | b
    methods = tuple(ca["models"]) + CONTROL
    cases = list(hypotheses(methods))
    require(len(cases) == len(set(cases)) == 5724, "Test family changed")
    table = [contrast(t, *case, data) for t, case in product(TASKS, cases)]
    holm(table)
    for r in table:
        r["direction"] = decision(r)
    means = []
    for t, m in product(TASKS, methods):
        d = [data[t, m, s] for s in SEEDS]
        avg = {}
        for k in d[0]:
            if k not in ("task", "model", "seed"):
                avg[k] = (
                    sum if k == "passed" or k.endswith("_beats_bound") else fmean
                )(r[k] for r in d)
        means.append(dict(task=t, model=m, n=len(d), **avg))
    write_csv(OUT / "blend_fits.csv", list(data.values()))
    write_csv(OUT / "blend_means.csv", means)
    write_csv(OUT / "blend_contrasts.csv", table)
    print(len(table), "tests", sum(abs(r["direction"]) for r in table), "decisions")


if __name__ == "__main__":
    main()
