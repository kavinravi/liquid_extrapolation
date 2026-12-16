"""Paired tests of action transfer before and after a preference reversal."""

import json
from itertools import combinations, product

import numpy as np

from harness.storage import require
from scripts import frozen
from scripts.compare import holm, write_csv
from scripts.crossover import GRIDS, LAWS, ORDERS, PROBES
from scripts.crossover_transfer import FIXED, SOURCES
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT

SEEDS = tuple(s for group in frozen.BLOCKS.values() for s in group)
PANELS = {k: (k,) for k in LAWS} | {"all": tuple(LAWS)}
SCORES = (
    *GRIDS,
    "binary",
    "either_wrong",
    "regret",
    "rmse",
    "movement",
    "order_floor",
    "assignment_floor",
)
PAIR = (
    "two_long",
    "two_short",
    "two_flip",
    "two_stable",
    "two_avg_flip",
    "two_delta",
    "two_regret",
    "two_split",
    "two_far",
    "three_long",
    "full_long",
)
OWN = (
    ("two_long", "chance"),
    ("two_short", "chance"),
    ("two_avg_flip", "chance"),
    ("two_long", "two_split"),
    ("two_long", "three_long"),
    ("three_long", "chance"),
    ("three_avg_flip", "chance"),
    ("three_long", "full_long"),
    ("full_long", "chance"),
    ("full_avg_flip", "chance"),
)


def collect(methods):
    data, checks = {}, {}
    for study, seeds in frozen.BLOCKS.items():
        for r in frozen.verified(OUT, "crossover", study, SOURCES):
            s, c = int(r["case_seed"]), r["control"]
            law, order, probe = r["law"], r["order"], r["probe"]
            model = r["model"] if c == "net" else c
            key = (model, s, law, order, probe)
            require(
                s in seeds
                and (
                    s == int(r["seed"]) and model in methods
                    if c == "net"
                    else c in FIXED and int(r["seed"]) == 0
                )
                and key not in data,
                "Unmatched draw",
            )
            v = {k: float(r[k]) for k in SCORES}
            require(
                all(
                    np.isfinite(z) and z >= 0 and (z <= 1 or k in ("rmse", "movement"))
                    for k, z in v.items()
                ),
                "Invalid decision scores",
            )
            for q in ("assignment_floor", "order_floor"):
                require(
                    checks.setdefault((*key[1:], q), v[q]) == v[q], "Changed targets"
                )
            require(
                min(v[g] for g in GRIDS) + 1e-12 >= v["assignment_floor"]
                and (probe != "tied" or all(v[g] == 0.5 for g in GRIDS)),
                "Impossible decision",
            )
            v["passed"] = int(r["passed"])
            data[key] = v
    require(
        set(data) == set(product([*methods, *FIXED], SEEDS, LAWS, ORDERS, PROBES)),
        "Missing decision scores",
    )
    return data


def group(data, model, laws):
    values = {"chance": np.full(len(SEEDS), 0.5)}
    for q in PROBES:
        block = [
            [[data[model, s, law, o, q] for s in SEEDS] for law in laws] for o in ORDERS
        ]
        gates = np.array([[[r["passed"] for r in t] for t in u] for u in block])
        require(
            np.all(gates == values.setdefault("passed", gates[0, 0])),
            "Changed qualification",
        )
        for metric in SCORES:
            a = np.array([[[r[metric] for r in t] for t in u] for u in block]).mean(1)
            values[q + "_" + metric] = a.mean(0)
            if metric == "long":
                values[q + "_flip"], values[q + "_stable"] = a
            if metric in ("short", "long"):
                values[q + "_avg_flip"] = values.get(q + "_avg_flip", 0) + a[0] / 2
        require(
            np.all(values[q + "_long"] + 1e-12 >= values[q + "_order_floor"]),
            "Exceeds oracle",
        )
        values[q + "_delta"] = values[q + "_long"] - values[q + "_short"]
        if q == "one" or (q == "two" and laws == ("transport",)):
            np.testing.assert_allclose(values[q + "_long"], 0.5, atol=1e-13, rtol=0)
    return values


def cases(methods):
    for a, b in combinations([*methods, *FIXED], 2):
        for k in PAIR:
            yield a, b, k, k
    for a, (k, j) in product([*methods, *FIXED], OWN):
        yield a, a, k, j


def direction(row):
    if row["qualified"] != row["n"] or row["p_holm"] > 0.05:
        return 0
    sign = 1 if row["benefit"] > 0 else -1
    votes = row["wins"] if sign == 1 else row["n"] - row["ties"] - row["wins"]
    margin = 0.03
    if row["metric"] == "two_regret":
        margin = max(0.002, 0.1 * max(row["target"], row["reference"]))
    if (
        abs(row["benefit"]) < margin
        or votes <= row["n"] // 2
        or sign * row["low" if sign == 1 else "high"] <= 0
    ):
        return 0
    return sign


def main():
    models = json.loads(
        (OUT.parent.parent / "configs/commission_dev_low.json").read_text()
    )["models"]
    methods = frozen.methods(models)
    data = collect(methods)
    tests = list(cases(methods))
    require(len(tests) == len(set(tests)) == 7290, "Changed comparisons")
    means, comparisons = [], []
    for panel, laws in PANELS.items():
        groups = {m: group(data, m, laws) for m in [*methods, *FIXED]}
        for m, v in groups.items():
            means.append(
                dict(
                    panel=panel,
                    model=m,
                    passed=int(v["passed"].sum()),
                    **{k: x.mean() for k, x in v.items() if k != "passed"},
                )
            )
        for a, b, k, j in tests:
            u, v = groups[a], groups[b]
            n = int((u["passed"] * v["passed"]).sum())
            comparisons.append(
                dict(
                    panel=panel,
                    model=a,
                    control=b,
                    metric=k,
                    ref=j,
                    target=u[k].mean(),
                    reference=v[j].mean(),
                    **statistics(v[j] - u[k], n),
                )
            )
    require(len(comparisons) == 36450, "Missing panels")
    holm(comparisons)
    for row in comparisons:
        row["direction"] = direction(row)
    write_csv(OUT / "crossover_means.csv", means)
    write_csv(OUT / "crossover_contrasts.csv", comparisons)
    print(
        len(comparisons),
        "tests",
        sum(abs(r["direction"]) for r in comparisons),
        "decisions",
    )


if __name__ == "__main__":
    main()
