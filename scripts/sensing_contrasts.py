"""One reading selected in light of what the device will have to do."""

import json
from itertools import combinations, product

import numpy as np

from harness.storage import require
from scripts import frozen
from scripts.commission_contrasts import PANELS, SEEDS
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.sensing_transfer import BLIND, BLIND_LOSS, FIXED, GRIDS, LAWS, SOURCES
from scripts.sweep_summary import OUT

SCORES = (
    "error",
    "loss",
    "cost",
    "oracle",
    "oracle_loss",
    "choice",
    "fixed",
    "fixed_loss",
    "other",
    "uniform",
    "last",
    "all",
    "changed",
    "empirical",
)
PAIR = (
    "short_error",
    "long_error",
    "delta_error",
    "long_loss",
    "delta_loss",
    "long_choice",
    "long_all",
    "split_error",
    "far_error",
    "long_cost",
)
OWN = (
    ("long_error", "floor"),
    ("long_loss", "floor_loss"),
    ("short_error", "floor"),
    ("split_error", "floor"),
    ("far_error", "floor"),
    ("long_error", "long_uniform"),
    ("long_error", "long_other"),
    ("long_error", "long_last"),
    ("long_error", "long_all"),
    ("long_choice", "floor"),
)


def collect(methods):
    scores, seen = {}, {}
    for study, seeds in frozen.BLOCKS.items():
        for r in frozen.verified(OUT, "sensing", study, SOURCES):
            seed, net, c = int(r["case_seed"]), r["model"], r["control"]
            m = net if c == "net" else c
            law, g = r["law"], r["grid"]
            key = m, seed, law, g
            require(
                seed in seeds
                and key not in scores
                and (
                    net in methods and int(r["seed"]) == seed
                    if c == "net"
                    else net == "reference" and c in FIXED and int(r["seed"]) == 0
                ),
                "Unmatched score",
            )
            val = {k: float(r[k]) for k in SCORES}
            require(
                all(
                    0 <= v and np.isfinite(v) and (v <= 1 or k == "cost")
                    for k, v in val.items()
                )
                and val["oracle"] <= val["choice"] + 1e-12
                and val["choice"] <= val["error"] + 1e-12
                and val["oracle_loss"] <= val["loss"] + 1e-12
                and val["fixed"] >= BLIND - 1e-12
                and val["fixed_loss"] >= BLIND_LOSS - 1e-12,
                "Impossible risk",
            )
            for k in ("oracle", "oracle_loss", "fixed", "fixed_loss"):
                uid = seed, law, "long" if g == "split" else g, k
                require(seen.setdefault(uid, val[k]) == val[k], "Changed target")
            require(
                seen.setdefault((m, seed, g), val["changed"]) == val["changed"],
                "Selection saw hidden law",
            )
            scores[key] = dict(passed=int(r["passed"]), **val)
    require(
        set(scores) == set(product([*methods, *FIXED], SEEDS, LAWS, GRIDS)),
        "Incomplete scores",
    )
    return scores


def group(data, model, laws):
    values = dict(
        floor=np.full(len(SEEDS), BLIND), floor_loss=np.full(len(SEEDS), BLIND_LOSS)
    )
    for g in GRIDS:
        rows = [[data[model, seed, law, g] for seed in SEEDS] for law in laws]
        qualified = np.array([[r["passed"] for r in row] for row in rows])
        require(
            np.all(qualified == values.setdefault("passed", qualified[0])),
            "Changed qualification",
        )
        for k in SCORES:
            values[g + "_" + k] = np.mean([[r[k] for r in row] for row in rows], axis=0)
    for k in ("error", "loss"):
        values["delta_" + k] = values["long_" + k] - values["short_" + k]
    return values


def cases(methods):
    for a, b in combinations(methods, 2):
        for k in PAIR:
            yield a, b, k, k
    for a, (k, j) in product(methods, OWN):
        yield a, a, k, j


def direction(r):
    if r["qualified"] != r["n"] or r["p_holm"] > 0.05:
        return 0
    sign = 1 if r["benefit"] > 0 else -1
    votes = r["wins"] if sign == 1 else r["n"] - r["ties"] - r["wins"]
    margin = {"loss": 0.01, "cost": 0.002}.get(r["metric"].split("_")[-1], 0.02)
    worse = r["reference" if sign == 1 else "target"]
    if (
        votes <= r["n"] // 2
        or sign * r["low" if sign == 1 else "high"] <= 0
        or abs(r["benefit"]) < max(margin, 0.1 * abs(worse))
    ):
        return 0
    return sign


def main():
    methods = frozen.methods(
        json.loads((OUT.parent.parent / "configs/commission_a.json").read_text())[
            "models"
        ]
    )
    data = collect(methods)
    names = [*methods, *FIXED]
    tests = list(cases(names))
    require(len(tests) == len(set(tests)) == 7030, "Changed design")
    means, comparisons = [], []
    for panel, laws in PANELS.items():
        groups = {m: group(data, m, laws) for m in names}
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
    require(len(comparisons) == 63270, "Missing comparison")
    holm(comparisons)
    for r in comparisons:
        r["direction"] = direction(r)
    write_csv(OUT / "sensing_means.csv", means)
    write_csv(OUT / "sensing_contrasts.csv", comparisons)
    print(
        len(comparisons),
        "tests",
        sum(abs(r["direction"]) for r in comparisons),
        "decisions",
    )


if __name__ == "__main__":
    main()
