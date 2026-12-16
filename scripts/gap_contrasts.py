"""Prespecified edge and training-draw comparisons for the difference-only test."""

import csv
import math
from itertools import combinations
from statistics import fmean

import numpy as np

from differentials import EDGES, GRIDS
from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.gap_controls import choose
from scripts.held_summary import read, save
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT
from scripts.voltage_contrasts import TYPES

BLOCKS = {"gap_a": range(87011, 87023), "gap_b": range(87091, 87103)}
CAL = range(86043, 86047)
N = 24
METRICS = ("single", "rmse", "order", "odd", "odd_order")
CLASSICAL = ("persist", "linear", "refit", "mirror")


def fields(grids):
    result = {}
    for k in grids:
        labels = [
            "rmse",
            "zero",
            *[f"cell{i:02d}" for i in range(12 if k == "id" else N)],
        ]
        result.update({(k, s): f"{k}_{s}" for s in labels})
        if k != "id":
            extra = ["discrepancy", "separate"]
            for tag in (*METRICS[1:], "zero"):
                extra.extend([tag, *[f"{tag}{i:02d}" for i in range(N)]])
            result.update({("gap_" + k, s): f"gap_{k}_{s}" for s in extra})
    return result


def vector(d, g, m):
    prefix = g + "_cell" if m == "single" else f"gap_{g}_{m}"
    values = np.array([d[f"{prefix}{i:02d}"] for i in range(N)])
    mean = d[g + "_rmse" if m == "single" else f"gap_{g}_{m}"]
    require(
        math.isclose(mean, values.mean(), abs_tol=1e-12, rel_tol=1e-10),
        "Wrong grouping",
    )
    require(
        np.isfinite(values).all()
        and values.min() >= 0
        and ("order" not in m or values.max() <= 1),
        "Invalid errors",
    )
    return values


def panel(name):
    cal = name not in BLOCKS
    seeds = CAL if cal else BLOCKS[name]
    cfg, rows = read(name, fields(["id"] if cal else ["id", *GRIDS]))
    require(
        cfg["tasks"] == ["gap_cal" if cal else "gap_transfer"]
        and tuple(cfg["seeds"]) == tuple(seeds)
        and len(cfg["models"]) == 32,
        "Unknown configuration",
    )
    for (_, m, _), r in rows.items():
        require(
            math.isclose(
                fmean(r[f"id_cell{i:02d}"] for i in range(12)),
                r["id_rmse"],
                rel_tol=1e-10,
            )
            and bool(r["passed"]) == (r["id_rmse"] < 0.5 * r["id_zero"]),
            "Inconsistent validation",
        )
        if cal:
            continue
        for k in GRIDS:
            p = "gap_" + k + "_"
            require(r[p + "odd"] <= r[p + "rmse"] + 1e-8, "Odd projection failed")
            if m == "blind_liquid":
                require(
                    r[p + "rmse"] >= r[p + "zero"] - 1e-6 and r[p + "order"] == 0.5,
                    "Blind orientation leak",
                )
            if m.startswith(("ridge_", "project_")):
                require(r[p + "discrepancy"] < 0.01, "Linear composition failed")
    save(name, cfg, rows)
    return cfg, rows


def selection():
    configs, profile = [], []
    for tag, rate in (("low", 0.001), ("high", 0.003)):
        cfg, rows = panel("gap_cal_" + tag)
        require(cfg["training"]["learning_rate"] == rate, "Wrong peak rate")
        configs.append(cfg)
        profile.append(
            dict(
                rate=rate,
                passed=sum(r["passed"] for r in rows.values()),
                rmse=fmean(r["id_rmse"] for r in rows.values()),
            )
        )
    require(configs[0]["models"] == configs[1]["models"], "Different methods")
    pick = min(range(2), key=lambda i: profile[i]["rmse"])
    write_csv(
        OUT / "gap_calibration.csv",
        [r | dict(selected=int(i == pick)) for i, r in enumerate(profile)],
    )
    print(profile)
    return configs[pick]


def references():
    with (OUT / "gap_controls_validation.csv").open() as f:
        rows = list(csv.DictReader(f))
    winner = choose(rows)
    require(
        winner == "local_0.1"
        and [r["model"] for r in rows if int(r["chosen"])] == [winner],
        "Control changed",
    )
    with (OUT / "gap_controls_test.csv").open() as f:
        test = list(csv.DictReader(f))
    lookup = {(r["grid"], r["model"]): r for r in test}
    require(len(lookup) == len(test) == 128, "Incomplete control table")
    result = {}
    for k in GRIDS:
        for m in CLASSICAL if k == "rapid" else CLASSICAL[:-1]:
            label = winner if m == "linear" else m
            d = {}
            for (g, s), out in fields([k]).items():
                row = lookup[g, label]
                require(int(row["chosen"]) == int(m == "linear"), "Wrong control")
                d[out] = float(row[s])
            result[k, m] = d
    return result


def robust(delta, single):
    require(delta.shape == (N,) and np.isfinite(delta).all(), "Bad gains")
    idx = np.arange(N)
    parts = np.repeat(np.arange(4), TYPES)
    omit = [
        delta[idx != i].mean() if single else delta[(idx != i) & (EDGES != i)].mean()
        for i in idx
    ]
    block = [delta[parts != k].mean() for k in range(4)]
    return dict(
        positive=int(sum(delta > 0)),
        negative=int(sum(delta < 0)),
        min_omit=min(omit),
        max_omit=max(omit),
        min_type=min(block),
        max_type=max(block),
        **{f"unit{i:02d}": v for i, v in enumerate(delta)},
    )


def decide(r):
    if r["qualified"] != N or r["p_holm"] > 0.05:
        return 0
    plus = r["benefit"] > 0
    sign = 1 if plus else -1
    threshold = (
        0.03
        if "order" in r["metric"]
        else max(2.0, 0.1 * abs(r["reference" if plus else "target"]))
    )
    votes = r["wins"] if plus else N - r["wins"] - r["ties"]
    units = r["positive" if plus else "negative"]
    limits = (
        ("low", "min_omit", "min_type") if plus else ("high", "max_omit", "max_type")
    )
    if (
        votes <= N / 2
        or units < 16
        or abs(r["benefit"]) < threshold
        or any(sign * r[k] <= 0 for k in (*limits, "normalized"))
    ):
        return 0
    return sign


def contrast(grid, values, passed):
    # Each matrix contains 24 training draws by 24 device or edge means.
    table = []

    def compare(a, b, m, j):
        x, y = values[a, m], values[b, j]
        delta = y - x
        require(delta.shape == (N, N), "Wrong number of draws or units")
        scale = values["persist", "single" if m == "single" else "rmse"]
        require((scale > 0).all(), "No persistence scale")
        qualified = int((passed[a] & passed[b]).sum())
        if a in CLASSICAL and b in CLASSICAL:
            stats = dict(
                n=0,
                qualified=0,
                wins=0,
                ties=0,
                benefit=delta.mean(),
                low="",
                high="",
                raw_p="",
                p=1.0,
            )
        else:
            stats = statistics(delta.mean(1), qualified)
        table.append(
            dict(
                grid=grid,
                model=a,
                control=b,
                metric=m,
                comparison=j,
                target=x.mean(),
                reference=y.mean(),
                **stats,
                normalized=delta.mean() if "order" in m else (delta / scale).mean(),
                **robust(delta.mean(0), m == "single"),
            )
        )

    for a, b in combinations(passed, 2):
        for m in METRICS:
            compare(a, b, m, m)
    for a in passed:
        compare(a, a, "rmse", "odd")
        compare(a, a, "order", "odd_order")
    return table


def main():
    chosen = selection()
    all_rows = {}
    for name in BLOCKS:
        cfg, rows = panel(name)
        require(
            cfg["models"] == chosen["models"] and cfg["training"] == chosen["training"],
            "Different training",
        )
        all_rows.update(rows)
    refs = references()
    table, means = [], []
    for g in GRIDS:
        methods = {
            m: [
                all_rows["gap_transfer", m, s]
                for group in BLOCKS.values()
                for s in group
            ]
            for m in cfg["models"]
        }
        methods.update({m: [r] * N for (k, m), r in refs.items() if k == g})
        values, passed = {}, {}
        p = f"gap_{g}_"
        for m, rows in methods.items():
            passed[m] = np.asarray([r.get("passed", 1) for r in rows], bool)
            for metric in (*METRICS, "zero"):
                values[m, metric] = np.stack([vector(r, g, metric) for r in rows])
            means.append(
                dict(
                    grid=g,
                    model=m,
                    n=N if m not in CLASSICAL else 0,
                    passed=int(sum(passed[m])) if m not in CLASSICAL else "",
                    **{k: values[m, k].mean() for k in (*METRICS, "zero")},
                    **{
                        k: fmean(r[p + k] for r in rows)
                        for k in ("separate", "discrepancy")
                    },
                )
            )
        for m in methods:
            np.testing.assert_allclose(
                values[m, "zero"], values["persist", "rmse"], rtol=1e-8, atol=1e-8
            )
        table.extend(contrast(g, values, passed))
    require(len(table) == 9312, "Modified test family")
    holm(table)
    for r in table:
        r["direction"] = decide(r)
    write_csv(OUT / "gap_means.csv", means)
    write_csv(OUT / "gap_contrasts.csv", table)
    print(len(table), sum(bool(r["direction"]) for r in table))


if __name__ == "__main__":
    main()
