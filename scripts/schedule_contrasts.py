"""A common test family for extrapolation, observation and decision quality."""

import math
from itertools import product
from statistics import fmean

from harness.storage import require
from plants import DESIGNS, LAWS
from scheduling import GRIDS
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.held_summary import plant, PLANT_GRIDS, DECISIONS
from scripts.orbit_contrasts import statistics
from scripts.response_filters import ARMS
from scripts.sweep_summary import OUT

SEEDS = tuple(range(71327, 71359))
TASKS = tuple("schedule_" + k for k in DESIGNS)

PAIRS = [
    ("liquid", other)
    for other in (
        "swiglu",
        "gru",
        "power",
        "affine",
        "liquid_const",
        "cfc",
        "low_rank",
        "two_stage_both",
        "filters",
        "quadratic",
    )
] + [
    ("power", "unit"),
    ("two_stage_both", "swiglu"),
    ("two_stage_both", "constant_both"),
    ("two_stage_both", "no_carry_both"),
    ("swi_liquid", "swi_decay"),
    ("swi_liquid", "swiglu"),
    ("split_both", "split_none"),
    ("split_rate", "split_none"),
    ("split_value", "split_none"),
    ("split_both", "split_rate"),
    ("split_both", "split_value"),
    ("split_value", "split_rate"),
    ("low_rank", "affine"),
    ("affine", "swiglu"),
]
MEASURES = (
    "id",
    "mild",
    "longer",
    "equal",
    "uneven",
    "margin",
    "grid",
    "regret_id",
    "regret_longer",
    "regret_equal",
    "regret_uneven",
    "regret_margin",
    "regret_grid",
    "missed_longer",
    "outside_longer",
)
INTERACT = ("longer", "margin", "grid", "regret_longer", "regret_margin")
CONTROLS = [
    ("liquid", k) for k in ("swiglu", "gru", "power", "affine", "liquid_const")
] + [
    ("power", "unit"),
    ("two_stage_both", "swiglu"),
    ("two_stage_both", "constant_both"),
    ("swi_liquid", "swi_decay"),
    ("split_both", "split_none"),
    ("split_value", "split_rate"),
    ("affine", "swiglu"),
]


def add_filters(name, cfg, data):
    pending = set(
        product(
            (t for t in cfg["tasks"] if not t.endswith("_visible")), ARMS, cfg["seeds"]
        )
    )
    for (t, m, s), source in rows(OUT / name / "filters.csv"):
        pending.remove((t, m, s))
        r = {k: float(source[k]) for k in PLANT_GRIDS}
        r.update(
            {
                a + "_" + g: float(source[f"choose_{g}_{a}"])
                for g in GRIDS
                for a in DECISIONS
            }
        )
        require(all(0 <= x < math.inf for x in r.values()), "Invalid filter error")
        r["passed"] = int(source["passed"])
        scale = float(source["scale_id"])
        require(
            r["passed"]
            == int(r["id"] < 0.8 * min(scale, float(source["persist_one"]))),
            "Inconsistent filter gate",
        )
        for a in ("", "regret_"):
            r[a + "margin"] = r[a + "longer"] - r[a + "id"]
            r[a + "grid"] = r[a + "uneven"] - r[a + "equal"]
        for task in {t, t.replace("_hidden", "_visible")}:
            ref = data[task, "swiglu", s]
            require(
                math.isclose(scale, ref["scale_id"], rel_tol=2e-6)
                and all(
                    math.isclose(r[k + g], ref[k + g], rel_tol=2e-6)
                    for g in GRIDS
                    for k in ("span_", "collisions_")
                ),
                "Mismatched filter examples",
            )
            data[task, m, s] = r
    require(not pending, "Missing classical controls")


def load():
    union = {}
    base = None
    for suffix, seeds in zip(("a", "b"), (SEEDS[:16], SEEDS[16:]), strict=True):
        name = "schedule_confirm_" + suffix
        cfg, fitted = plant(name)
        require(
            tuple(cfg["seeds"]) == seeds
            and tuple(cfg["tasks"]) == TASKS
            and len(cfg["models"]) == 18,
            "Changed replication",
        )
        add_filters(name, cfg, fitted)
        cfg.pop("seeds")
        base = base or cfg
        require(
            cfg == base and not (union.keys() & fitted.keys()), "Nonmatching cohorts"
        )
        union.update(fitted)
    models = tuple(base["models"]) + ARMS
    require(union.keys() == set(product(TASKS, models, SEEDS)), "Incomplete panel")
    return union, models


def comparisons():
    for task, (model, control), metric in product(TASKS, PAIRS, MEASURES):
        yield task, "", model, control, metric
    for law, (model, control), metric in product(LAWS, CONTROLS, INTERACT):
        task = "schedule_" + law + "_"
        yield task + "hidden", task + "visible", model, control, metric
        if law in ("lag", "valve"):
            yield task + "hidden", task + "direct", model, control, metric


def loss(r, metric, normalize):
    if not normalize or metric.startswith("regret_"):
        return r[metric]
    if metric == "margin":
        return r["longer"] / r["scale_longer"] - r["id"] / r["scale_id"]
    return r[metric] / r["scale_longer"]


def compare(data, seeds, task, other, model, control, metric):
    paired = []
    normalize = other.endswith("_direct")
    for s in seeds:
        group = [data[t, m, s] for t in (task, other) if t for m in (model, control)]
        a, b, *rest = [loss(r, metric, normalize) for r in group]
        if other:
            # A positive difference means a larger benefit in the hidden view.
            a, b = a - rest[0], b - rest[1]
        paired.append((a, b, all(r["passed"] for r in group)))
    target, reference, ok = zip(*paired, strict=True)
    stats = statistics([b - a for a, b, _ in paired], sum(ok))
    return dict(
        task=task,
        other=other,
        model=model,
        control=control,
        metric=metric,
        normalized=int(normalize),
        target=fmean(target),
        reference=fmean(reference),
        **stats,
    )


def direction(row):
    if row["qualified"] != row["n"] or row["p_holm"] > 0.05:
        return 0
    gap = row["benefit"]
    sign = 1 if gap > 0 else -1
    wins = row["wins"] if sign == 1 else row["n"] - row["wins"] - row["ties"]
    if wins <= row["n"] / 2:
        return 0
    if (row["low"] if sign == 1 else -row["high"]) <= 0:
        return 0
    units = row["metric"].split("_")[0]
    threshold = {"regret": 0.005, "missed": 0.02, "outside": 0.02}.get(units, 0.001)
    if row["other"]:
        threshold = 0.01 if row["normalized"] and units != "regret" else 0.005
    else:
        worse = row["reference"] if sign == 1 else row["target"]
        threshold = max(threshold, 0.10 * abs(worse))
    return sign if abs(gap) >= threshold else 0


def main():
    data, models = load()
    means = []
    for task, m in product(TASKS, models):
        block = [data[task, m, s] for s in SEEDS]
        scores = MEASURES + tuple(a + "_" + k for k in GRIDS for a in DECISIONS)
        means.append(
            dict(
                task=task,
                model=m,
                n=len(block),
                passed=sum(r["passed"] for r in block),
                **{k: fmean(r[k] for r in block) for k in dict.fromkeys(scores)},
            )
        )
    comp = list(comparisons())
    require(len(comp) == len(set(comp)) == 3960, "Changed comparisons")
    tests = [compare(data, SEEDS, *c) for c in comp]
    holm(tests)
    for row in tests:
        row["direction"] = direction(row)
    write_csv(OUT / "schedule_means.csv", means)
    write_csv(OUT / "schedule_contrasts.csv", tests)
    print(
        len(tests),
        "contrasts,",
        sum(abs(r["direction"]) for r in tests),
        "passed in either direction",
    )


if __name__ == "__main__":
    main()
