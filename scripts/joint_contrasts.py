"""Can the joint forecast beat even an additive rule given every late label?"""

import csv
from itertools import combinations, product
from statistics import fmean

from harness.storage import require
from joint import CORE, EXTRA, GROUPS, LAWS, STUDIES, TASK_NAMES
from scripts.compare import holm, write_csv
from scripts.early_contrasts import contrast, direction
from scripts.held_summary import read
from scripts.joint_controls import CONTROLS, SEEDS, TABLE
from scripts.sweep_summary import OUT

METHODS = {
    mode + "_" + arm: dict(arm=arm, mode=mode)
    for mode in ("plain", "odd", "local")
    for arm in (CORE + EXTRA if mode == "odd" else CORE)
}
PAIR = ("short", "error", "growth", "either_flip", "either_stable", "regret")
BOUNDS = ("short", "error", "either_flip", "either_stable")
MEASURES = tuple(k for k in PAIR if k != "growth") + ("rmse", "ties", *LAWS)
FIELDS = {(g, k): g + "_" + k for g, k in product(GROUPS, MEASURES)} | {
    ("id", k): "id_" + k for k in ("rmse", "zero", "error")
}
MODELS = (
    tuple(t.split("_")[1] + "_" + m for t, m in product(TASK_NAMES, METHODS)) + CONTROLS
)


def collect():
    all_fits = {}
    for name, block in STUDIES.items():
        cfg, records = read(name, FIELDS)
        require(
            tuple(cfg["tasks"]) == TASK_NAMES
            and tuple(cfg["seeds"]) == tuple(block)
            and tuple(cfg["models"]) == tuple(METHODS)
            and cfg["eval_size"] == 8192
            and cfg["training"]["steps"] * cfg["training"]["batch_size"] == 65536
            and all(cfg["models"][m]["kwargs"] == args for m, args in METHODS.items()),
            "Wrong training grid",
        )
        for (t, m, s), r in records.items():
            all_fits[t.split("_")[1] + "_" + m, s] = r
    with TABLE.open() as f:
        for row in csv.DictReader(f):
            m, s = row["model"], int(row["seed"])
            require(m in CONTROLS and (m, s) not in all_fits, "Unexpected reference")
            d = {k: float(row[k]) for k in FIELDS.values()}
            all_fits[m, s] = d | dict(passed=int(d["id_rmse"] < 0.5 * d["id_zero"]))
    require(set(all_fits) == set(product(MODELS, SEEDS)), "Unmatched panel")
    data = {m: [] for m in MODELS}
    zero = {}
    for m, s in product(MODELS, SEEDS):
        r = all_fits[m, s]
        require(
            r["passed"] == int(r["id_rmse"] < 0.5 * r["id_zero"])
            and zero.setdefault(s, r["id_zero"]) == r["id_zero"],
            "ID mismatch",
        )
        d = {k: r[k] for k in (*FIELDS.values(), "passed")} | dict(
            chance=0.5, additive=0.25
        )
        for g in GROUPS:
            v = {k: d[g + "_" + k] for k in MEASURES}
            require(
                all(
                    0 <= a < float("inf") and (a <= 1 or k in ("regret", "rmse"))
                    for k, a in v.items()
                )
                and abs(v["error"] - fmean(v[t] for t in LAWS)) < 1e-12,
                "Invalid error",
            )
            if m.endswith("local_swiglu"):
                require(v["error"] == 0.5, "Unexpected information across tokens")
            d[g + "_growth"] = v["error"] - v["short"]
        data[m].append(d)
    return data


def hypotheses():
    for g in GROUPS:
        for (a, b), k in product(combinations(MODELS, 2), PAIR):
            yield a, b, g + "_" + k, g + "_" + k
        for m, k in product(MODELS, BOUNDS):
            yield m, m, g + "_" + k, "additive" if k == "error" else "chance"


def main():
    data = collect()
    panel = list(hypotheses())
    require(len(set(panel)) == len(panel) == 17510, "Missing comparisons")
    tests = [contrast(data, *args) for args in panel]
    holm(tests)
    for r in tests:
        r["direction"] = direction(r)
    means = [
        dict(
            model=m,
            n=len(rows),
            **{
                k: (sum if k == "passed" else fmean)(d[k] for d in rows)
                for k in rows[0]
            },
        )
        for m, rows in data.items()
    ]
    write_csv(OUT / "joint_means.csv", means)
    write_csv(OUT / "joint_contrasts.csv", tests)
    print(len(tests), "tests", sum(abs(r["direction"]) for r in tests), "decisions")


if __name__ == "__main__":
    main()
