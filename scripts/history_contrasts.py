"""Matched-history effects, counterfactual memory swaps and corrective choices."""

from itertools import product
import math
import re
from statistics import fmean

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.history_probe import TASKS, GRIDS
from scripts.history_controls import REFERENCES, HEURISTICS
from scripts.history_transfer import BLOCKS, SOURCES
from scripts.orbit_contrasts import statistics
from scripts.sweep_audit import ROOT, OUT, load, file_hash

SEEDS = tuple(s for group in BLOCKS.values() for s in group)
GRAFTS = ("liquid", "two_stage_both")
CONTROLS = ("swiglu", "gru", "power", "affine", "liquid_const", "low_rank", *REFERENCES)
PAIRS = (
    *product(GRAFTS, CONTROLS),
    ("liquid", "two_stage_both"),
    ("two_stage_both", "constant_both"),
    ("two_stage_both", "no_carry_both"),
)
LOSSES = ("rmse", "relative", "contrast", "common", "regret", "wrong")
WITHIN = (
    ("relative", "unit"),
    ("contrast", "unit"),
    ("regret", "blind_regret"),
    ("wrong", "blind_error"),
    ("relative", "swapped"),
    ("attention", "recurrent"),
)
BOUNDS = ("blind_rmse", "blind_error", "blind_regret")


def verified(out, module, study, source_files):
    name = f"{module}_{study[-1]}"
    summary = load(out / f"{name}_receipt.json")
    plan = load(out / study / "plan.json")
    file = out / f"{name}_scores.csv"
    methods = plan["config"]["models"]
    seeds = BLOCKS[study]
    require(
        list(seeds) == plan["config"]["seeds"]
        and len(methods) == 18
        and summary["study"] == plan["identity"]
        and summary["scores"] == file_hash(file)
        and summary["sources"]
        == {s + ".py": file_hash(ROOT / f"scripts/{s}.py") for s in source_files},
        "Wrong history study",
    )
    files = {f"{t}_{s}.npz" for t, s in product(TASKS, seeds)}
    for entry in summary["runs"]:
        require(
            entry["raw"] in files
            and re.fullmatch("[a-f0-9]{64}", entry["sha256"])
            and 0 < entry["seconds"] < math.inf,
            "Bad raw receipt",
        )
        files.remove(entry["raw"])
    require(not files, "Missing probe arrays")
    trials = dict(rows(out / study / "report/trials.csv"))
    pending = set(product(TASKS, methods, seeds, (0, 1), GRIDS))
    weights = {}
    for key, r in rows(file):
        t, m, s = key
        item = (*key, int(r["tail"]), r["grid"])
        trial = trials[key]
        require(
            item in pending
            and r["trial"] == trial["trial"]
            and trial["status"] == "ok"
            and trial["attempt"] == "1"
            and trial["study_id"] == summary["study"]
            and int(r["passed"]) == int(trial["id_ok"] == "True")
            and re.fullmatch("[a-f0-9]{64}", r["weights"])
            and weights.setdefault(key, r["weights"]) == r["weights"],
            "Changed prediction or fit",
        )
        pending.remove(item)
        yield r
    require(not pending, "Missing history rows")


def collect():
    data = {}
    boundary = {}

    def add(r):
        t, g, s, m, k = r["task"], r["grid"], int(r["seed"]), r["model"], int(r["tail"])
        key = t, k, g, m, s
        required = ("regret", "wrong", "blind_regret", "blind_error")
        if m not in HEURISTICS:
            required = (
                *required,
                "blind_rmse",
                "slope",
                "rmse",
                "contrast",
                "relative",
                "common",
            )
        if m not in HEURISTICS + REFERENCES:
            required = (*required, "recurrent", "attention", "swapped")
        values = {i: float(r[i]) for i in required}
        require(
            key not in data and all(math.isfinite(v) for v in values.values()),
            "Bad probe scores",
        )
        for b in BOUNDS:
            if b in values:
                match = boundary.setdefault((t, k, g, s, b), values[b])
                require(
                    math.isclose(values[b], match, abs_tol=1e-10, rel_tol=1e-9),
                    "Different blind limit",
                )
        if "slope" in values:
            require(
                math.isclose(
                    values["relative"] * values["blind_rmse"],
                    values["rmse"],
                    abs_tol=1e-10,
                )
                and math.isclose(
                    values["relative"] ** 2,
                    values["contrast"] ** 2 + values["common"] ** 2,
                    abs_tol=1e-10,
                ),
                "Changed risk decomposition",
            )
        if "recurrent" in values:
            require(
                math.isclose(
                    values["recurrent"] + values["attention"],
                    values["slope"],
                    abs_tol=1e-11,
                ),
                "Changed intervention",
            )
        data[key] = values | dict(unit=1.0, passed=int(r.get("passed", 1)))

    for study in BLOCKS:
        for r in verified(OUT, "history", study, SOURCES):
            add(r)
    for _, r in rows(OUT / "history_controls.csv"):
        require(r["model"] in REFERENCES + HEURISTICS, "Unexpected comparator")
        add(r)
    models = tuple(load(OUT / "schedule_confirm_a/plan.json")["config"]["models"])
    require(
        set(data)
        == set(product(TASKS, (0, 1), GRIDS, models + REFERENCES + HEURISTICS, SEEDS)),
        "Incomplete paired data",
    )
    return data, models


def tests(models):
    for task, tail in product(TASKS, (0, 1)):
        for grid, model, (metric, ref) in product(GRIDS, models, WITHIN):
            yield task, tail, grid, model, model, metric, ref
        for grid in (*GRIDS, "change"):
            for (a, b), metric in product(PAIRS, LOSSES):
                yield task, tail, grid, a, b, metric, metric
            for a, b, metric in product(GRAFTS, HEURISTICS, ("regret", "wrong")):
                yield task, tail, grid, a, b, metric, metric


def compare(data, t, k, g, a, b, metric, ref):
    def value(model, s, field):
        def read(grid):
            return data[t, k, grid, model, s][field]

        return read("longer") - read("ordinary") if g == "change" else read(g)

    x = [value(a, s, metric) for s in SEEDS]
    y = [value(b, s, ref) for s in SEEDS]
    qualified = sum(
        all(data[t, k, grid, m, s]["passed"] for m in (a, b) for grid in GRIDS)
        for s in SEEDS
    )
    return dict(
        task=t,
        tail=k,
        grid=g,
        model=a,
        control=b,
        metric=metric,
        ref=ref,
        target=fmean(x),
        reference=fmean(y),
        **statistics([v - u for u, v in zip(x, y, strict=True)], qualified),
    )


def decision(r):
    b = r["benefit"]
    sign = 1 if b > 0 else -1
    count = r["wins"] if b > 0 else r["n"] - r["wins"] - r["ties"]
    minimum = {"regret": 0.0005, "wrong": 0.02, "rmse": 0.001, "attention": 0.1}.get(
        r["metric"], 0.05
    )
    if r["metric"] != "attention":
        minimum = max(minimum, 0.1 * abs(max(r["target"], r["reference"])))
    if (
        r["qualified"] != r["n"]
        or r["p_holm"] > 0.05
        or count <= r["n"] / 2
        or abs(b) < minimum
        or (r["low"] if b > 0 else -r["high"]) <= 0
    ):
        return 0
    return sign


def main():
    data, models = collect()
    means = []
    for t, k, g, m in product(TASKS, (0, 1), GRIDS, models + REFERENCES + HEURISTICS):
        group = [data[t, k, g, m, s] for s in SEEDS]
        means.append(
            dict(
                task=t,
                tail=k,
                grid=g,
                model=m,
                n=len(group),
                passed=sum(r["passed"] for r in group),
                **{
                    name: fmean(r[name] for r in group)
                    for name in group[0]
                    if name not in ("unit", "passed")
                },
            )
        )
    family = list(tests(models))
    require(len(family) == len(set(family)) == 4944, "Wrong test family")
    table = [compare(data, *args) for args in family]
    holm(table)
    for r in table:
        r["direction"] = decision(r)
    write_csv(OUT / "history_means.csv", means)
    write_csv(OUT / "history_contrasts.csv", table)
    print(len(table), sum(abs(r["direction"]) for r in table))


if __name__ == "__main__":
    main()
