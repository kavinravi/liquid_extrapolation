"""Which projection identifies reversals, holding model weights and early observations fixed?"""

import csv
import math
from itertools import combinations, product
from statistics import fmean

from harness.storage import require
from joint import CORE, EXTRA
from scripts.compare import holm, write_csv
from scripts.early_contrasts import contrast, direction
from scripts.held_summary import read
from scripts.share_controls import METHODS, SEEDS, TABLE
from scripts.sweep_summary import OUT
from shares import GROUPS, RULES, STUDIES, TASK_NAMES, GEOMETRIES

ARMS = {
    g + "_" + a: dict(geometry=g, arm=a)
    for g in GEOMETRIES
    for a in (CORE + EXTRA if g == "equal" else CORE)
}
CONTROLS = tuple("neighbors_" + k for k in METHODS)
MODELS = tuple(
    t.split("_")[1] + "_" + a for t, a in product(TASK_NAMES, (*ARMS, *CONTROLS))
)
METRICS = ("error", "either_flip", "either_stable", "regret")
MEASURES = tuple(r + "_" + k for r, k in product(RULES, (*METRICS, "ties")))
FIELDS = {(g, m): g + "_" + m for g, m in product(GROUPS, ("short", *MEASURES))} | {
    ("id", k): "id_" + k
    for k in ("rmse", "zero", "ratio_rmse", "ratio_zero", "ratio30_error")
}


def collect():
    raw = {}
    for n, block in STUDIES.items():
        cfg, fits = read(n, FIELDS)
        require(
            tuple(cfg["tasks"]) == TASK_NAMES
            and tuple(cfg["seeds"]) == tuple(block)
            and tuple(cfg["models"]) == tuple(ARMS)
            and all(
                cfg["models"][m] == dict(factory="shares:Forecast", kwargs=args)
                for m, args in ARMS.items()
            )
            and cfg["training"]["steps"] * cfg["training"]["batch_size"] == 65536
            and cfg["eval_size"] == 8192,
            "Unmatched neural grid",
        )
        for (t, m, s), r in fits.items():
            raw[t.split("_")[1] + "_" + m, s] = r
    with TABLE.open() as f:
        for r in csv.DictReader(f):
            key = r["model"], int(r["seed"])
            require(key not in raw, "Repeated numerical fit")
            values = {k: float(r[k]) for k in FIELDS.values()}
            raw[key] = values | dict(
                passed=int(values["id_rmse"] < 0.5 * values["id_zero"])
            )
    require(set(raw) == set(product(MODELS, SEEDS)), "Missing forecast panel")
    data = {m: [] for m in MODELS}
    zeros = {}
    for m, s in product(MODELS, SEEDS):
        r = raw[m, s]
        z = (r["id_zero"], r["id_ratio_zero"])
        require(
            zeros.setdefault(s, z) == z
            and r["passed"] == int(r["id_rmse"] < 0.5 * r["id_zero"]),
            "Unmatched validation targets",
        )
        row = {k: r[k] for k in (*FIELDS.values(), "passed")} | dict(
            additive=0.25, chance=0.5
        )
        for g in GROUPS:
            for k in ("short", *MEASURES):
                v = row[g + "_" + k]
                require(
                    0 <= v < math.inf and (k.endswith("regret") or v <= 1),
                    "Invalid score",
                )
            for rule in RULES:
                key = g + "_" + rule + "_"
                err = row[key + "error"]
                early = row[g + "_short"]
                joint = (row[key + "either_flip"] + row[key + "either_stable"]) / 2
                require(
                    max(early, err) <= joint + 1e-12 and joint <= early + err + 1e-12,
                    "Invalid paired error",
                )
                if m.endswith("local_swiglu"):
                    require(err == 0.5, "Unexpected communication")
            row[g + "_ratio30_growth"] = row[g + "_ratio30_error"] - early
        data[m].append(row)
    return data


def hypotheses():
    for group in GROUPS:
        g = group + "_"
        for m in MODELS:
            yield m, m, g + "short", "chance"
            for a, k in product(RULES, METRICS[:3]):
                yield m, m, g + a + "_" + k, "additive" if k == "error" else "chance"
            for (a, b), k in product(combinations(RULES, 2), METRICS):
                yield m, m, g + a + "_" + k, g + b + "_" + k
        for (a, b), k in product(
            combinations(MODELS, 2),
            ("short", "ratio30_growth", *["ratio30_" + k for k in METRICS]),
        ):
            yield a, b, g + k, g + k


def main():
    data = collect()
    panel = list(hypotheses())
    require(len(panel) == len(set(panel)) == 59808, "Different family")
    tests = [contrast(data, *key) for key in panel]
    holm(tests)
    for r in tests:
        r["direction"] = direction(r)
    means = [
        dict(
            model=m,
            n=len(items),
            **{
                k: (sum if k == "passed" else fmean)(r[k] for r in items)
                for k in items[0]
            },
        )
        for m, items in data.items()
    ]
    write_csv(OUT / "share_means.csv", means)
    write_csv(OUT / "share_contrasts.csv", tests)
    print(len(tests), "tests", sum(abs(r["direction"]) for r in tests), "decisions")


if __name__ == "__main__":
    main()
