"""Two-reading transfer to a deadline after the first possible reversal."""

import argparse
import csv
from itertools import combinations, product
from statistics import fmean

from early import GROUPS, LAWS, ORDERS, TIMES
from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.early_controls import BASELINES, BLOCKS, EVAL, EXAMPLES, SEEDS
from scripts.held_summary import read, save
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT

METRICS = ("rmse", "error", "zero", "regret", "ties", *LAWS, *ORDERS)
EVENTS = ("order", "either", "either_flip", "either_stable")
CAL = {
    (t, k): t + "_" + k
    for t, k in product(("id", "short"), (*METRICS, "joint", "velocity"))
}
FIELDS = {
    (g + t, k): g + t + "_" + k
    for g in GROUPS
    for t in (
        ("id", "long", "project_long") if g else (*TIMES, "project_long", "project_far")
    )
    for k in (
        *METRICS,
        *(() if t.startswith("project") else ("joint", "velocity")),
        *(EVENTS if not g and (t.endswith("long") or t.endswith("far")) else ()),
    )
}
RAW = ("long_error", "long_rmse", "long_regret", "long_either", "long_order", "delta")
PAIR = (
    "id_rmse",
    "short_error",
    *("project_" + k for k in RAW),
    "project_long_either_flip",
    "project_long_either_stable",
    "project_far_error",
    *(g + "project_long_error" for g in GROUPS if g),
)


def selection():
    plans, rows = [], []
    for name, rate in (("early_dev_low", 0.001), ("early_dev_high", 0.003)):
        cfg, fits = read(name, CAL)
        require(
            cfg["tasks"] == ["early_dev"]
            and cfg["seeds"] == list(range(128003, 128007))
            and cfg["training"]["learning_rate"] == rate
            and len(cfg["models"]) == 16
            and len(fits) == 64
            and cfg["eval_size"] == 4096,
            "Wrong early validation grid",
        )
        save(name, cfg, fits)
        rows.append(
            dict(
                name=name,
                rate=rate,
                passed=sum(d["passed"] for d in fits.values()),
                error=fmean(
                    d[t + "_joint"] for d, t in product(fits.values(), ("id", "short"))
                ),
            )
        )
        plans.append(cfg)
    a, b = plans
    require(
        a | {"training": a["training"] | {"learning_rate": 0.003}} == b,
        "Changed validation",
    )
    chosen = int(rows[1]["error"] < rows[0]["error"])
    for j, r in enumerate(rows):
        r["selected"] = int(j == chosen)
    write_csv(OUT / "early_validation.csv", rows)
    print(rows)
    return plans[chosen]


def configuration(dev, name):
    return dev | dict(seeds=list(BLOCKS[name]), tasks=["early_test"], eval_size=EVAL)


def collect(dev):
    raw = {}
    for name in BLOCKS:
        cfg, fits = read(name, FIELDS)
        require(
            cfg == configuration(dev, name)
            and cfg["training"]["steps"] * cfg["training"]["batch_size"] == EXAMPLES,
            "Changed extrapolation study",
        )
        for (_, m, s), r in fits.items():
            raw[m, s] = r
    bounds = {}
    with (OUT / "early_controls.csv").open() as f:
        for r in csv.DictReader(f):
            m, s = r["model"], int(r["seed"])
            require(m in BASELINES and (m, s) not in raw, "Unexpected comparison")
            limits = {g + "linear": float(r[g + "linear"]) for g in GROUPS}
            require(
                bounds.setdefault(s, limits) == limits
                and all(0.125 <= v <= 0.5 for v in limits.values()),
                "Inconsistent linear limit",
            )
            d = raw[m, s] = {k: float(r[k]) for k in FIELDS.values()}
            d["passed"] = int(d["id_rmse"] < 0.5 * d["id_zero"])
    methods = (*dev["models"], *BASELINES)
    require(set(raw) == set(product(methods, SEEDS)), "Incomplete panel")
    checks = {}
    data = {m: [] for m in methods}
    for m, s in product(methods, SEEDS):
        r = raw[m, s]
        d = (
            {k: r[k] for k in (*FIELDS.values(), "passed")}
            | bounds[s]
            | {"chance": 0.5}
        )
        require(d["passed"] == int(d["id_rmse"] < 0.5 * d["id_zero"]), "Gate changed")
        for (t, k), field in FIELDS.items():
            x = d[field]
            require(
                0 <= x < float("inf")
                and (x <= 1 or k in ("rmse", "regret", "velocity", "joint", "zero")),
                "Invalid error",
            )
            if k == "zero":
                require(checks.setdefault((s, t), x) == x, "Changed responses")
            if k == "error":
                require(
                    abs(x - 0.5 * (d[t + "_flip"] + d[t + "_stable"])) < 1e-12
                    and abs(x - fmean(d[t + "_" + k] for k in LAWS)) < 1e-12,
                    "Changed grouping",
                )
            if k == "transport" and (t.endswith("long") or t.endswith("far")):
                require(x == 0.5, "Transport leaked ordering")
        for p in ("", "project_"):
            d[p + "delta"] = d[p + "long_error"] - d["short_error"]
        data[m].append(d)
    return data


def hypotheses(neural):
    methods = (*neural, *BASELINES)
    for roster, scores in ((methods, PAIR), (neural, RAW)):
        for (a, b), k in product(combinations(roster, 2), scores):
            yield a, b, k, k
    for m in methods:
        yield m, m, "short_error", "chance"
        for k in ("error", *EVENTS):
            yield m, m, "project_long_" + k, "chance"
            if m in neural:
                yield m, m, "long_" + k, "chance"
        for g in GROUPS:
            yield m, m, g + "project_long_error", g + "linear"
            if g:
                yield m, m, "project_long_error", g + "project_long_error"
        if m in neural:
            yield m, m, "long_error", "linear"
            for k in RAW:
                yield m, m, "project_" + k, k


def contrast(data, a, b, k, j):
    x, y = data[a], data[b]
    delta = [v[j] - u[k] for u, v in zip(x, y, strict=True)]
    qualified = sum(u["passed"] * v["passed"] for u, v in zip(x, y, strict=True))
    return dict(
        model=a,
        control=b,
        metric=k,
        reference_metric=j,
        target=fmean(u[k] for u in x),
        reference=fmean(v[j] for v in y),
        **statistics(delta, qualified),
    )


def direction(r):
    if r["qualified"] != r["n"] or r["p_holm"] > 0.05:
        return 0
    sign = 1 if r["benefit"] > 0 else -1
    votes = r["wins"] if sign == 1 else r["n"] - r["wins"] - r["ties"]
    threshold = 0.01 if r["reference_metric"].endswith("linear") else 0.02
    if r["metric"].endswith(("regret", "rmse")):
        threshold = max(0.001, 0.1 * max(r["target"], r["reference"]))
    if (
        abs(r["benefit"]) < threshold
        or sign * r["low" if sign == 1 else "high"] <= 0
        or votes <= r["n"] // 2
    ):
        return 0
    return sign


def main():
    dev = selection()
    data = collect(dev)
    cases = list(hypotheses(dev["models"]))
    require(len(cases) == len(set(cases)) == 3832, "Changed test family")
    results = [contrast(data, *key) for key in cases]
    holm(results)
    for r in results:
        r["direction"] = direction(r)
    means = [
        dict(
            model=m,
            n=len(v),
            **{k: (sum if k == "passed" else fmean)(d[k] for d in v) for k in v[0]},
        )
        for m, v in data.items()
    ]
    write_csv(OUT / "early_means.csv", means)
    write_csv(OUT / "early_contrasts.csv", results)
    print(
        len(results),
        "comparisons",
        sum(abs(r["direction"]) for r in results),
        "decisions",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", action="store_true")
    if p.parse_args().calibration:
        selection()
    else:
        main()
