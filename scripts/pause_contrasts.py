"""Paired changes in corrective forecasts when commands start arriving less often."""

from itertools import combinations, product
import math
import re
from statistics import fmean

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.history_controls import REFERENCES
from scripts.orbit_contrasts import statistics
from scripts.pause_transfer import (
    BLOCKS,
    TASKS,
    MODELS,
    COUNTS,
    GOALS,
    GRIDS,
    SOURCES,
    views,
)
from scripts.sweep_audit import ROOT, OUT, load, file_hash

SEEDS = sum(BLOCKS.values(), ())
TARGETS = ("liquid", "two_stage_both")
LOSSES = dict(wrong=0.02, regret=0.0005, rmse=0.001)
DESIGNS = tuple(
    (k, v, u)
    for k in COUNTS
    for v in views(k)
    for u in GOALS
    if not (v == "missing" and u == "hold")
)


def verified(out, module, study, source_files):
    name = f"{module}_{study[-1]}"
    file = out / f"{name}_scores.csv"
    receipt = load(out / f"{name}_receipt.json")
    plan = load(out / study / "plan.json")
    seeds = BLOCKS[study]
    require(
        receipt["study"] == plan["identity"]
        and list(seeds) == plan["config"]["seeds"]
        and receipt["sources"]
        == {s + ".py": file_hash(ROOT / f"scripts/{s}.py") for s in source_files}
        and receipt["scores"] == file_hash(file),
        "Changed pause study",
    )
    files = {f"{t}_{s}.npz" for t, s in product(TASKS, seeds)}
    for entry in receipt["runs"]:
        require(
            entry["raw"] in files
            and re.fullmatch("[0-9a-f]{64}", entry["sha256"])
            and 0 < entry["seconds"] < math.inf,
            "Unexpected raw array",
        )
        files.remove(entry["raw"])
    require(not files, "Missing raw array")
    trials = dict(rows(out / study / "report/trials.csv"))
    pending = set(product(TASKS, MODELS, seeds, DESIGNS, GRIDS))
    weights = {}
    for key, r in rows(file):
        item = (*key, (int(r["previous"]), r["view"], r["goal"]), r["grid"])
        trial = trials[key]
        require(
            item in pending
            and trial["trial"] == r["trial"]
            and trial["attempt"] == "1"
            and trial["study_id"] == receipt["study"]
            and trial["status"] == "ok"
            and int(r["passed"]) == int(trial["id_ok"] == "True")
            and re.fullmatch("[0-9a-f]{64}", r["weights"])
            and weights.setdefault(key, r["weights"]) == r["weights"],
            "Unexpected fit",
        )
        pending.remove(item)
        yield r
    require(not pending, "Incomplete records")


def collect():
    data, labels = {}, {}
    pending = set(product(TASKS, DESIGNS, GRIDS, MODELS + REFERENCES, SEEDS))

    def add(r):
        t, s, m, k, v, u, g = (
            r["task"],
            int(r["seed"]),
            r["model"],
            int(r["previous"]),
            r["view"],
            r["goal"],
            r["grid"],
        )
        key = t, (k, v, u), g, m, s
        a = {metric: float(r[metric]) for metric in (*LOSSES, "oracle", "opportunity")}
        require(
            key in pending
            and all(math.isfinite(x) and x >= 0 for x in a.values())
            and a["wrong"] <= 1
            and a["regret"] <= a["opportunity"] + 1e-12,
            "Invalid pause observation",
        )
        pending.remove(key)
        for field in ("oracle", "opportunity"):
            same = labels.setdefault((t, k, u, g, s, field), a[field])
            require(
                math.isclose(same, a[field], rel_tol=1e-9, abs_tol=1e-11),
                "Different possible outcomes",
            )
        data[key] = a | dict(passed=int(r["passed"]))

    for study in BLOCKS:
        for r in verified(OUT, "pause", study, SOURCES):
            add(r)
    for _, r in rows(OUT / "pause_controls.csv"):
        require(r["model"] in REFERENCES and r["passed"] == "1", "Unknown reference")
        add(r)
    require(not pending, "Missing results")
    return data


def interventions():
    for goal in GOALS:
        for i, j in combinations(COUNTS, 2):
            yield (i, "measured", goal), (j, "measured", goal)
        for k in (1, 8):
            for a, b in combinations(("measured", "split", "dense"), 2):
                yield (k, a, goal), (k, b, goal)
    for k in COUNTS:
        yield (k, "measured", "zero"), (k, "missing", "zero")


def panel():
    for d, m, c in product(DESIGNS, TARGETS, MODELS + REFERENCES):
        if m != c and (m, c) != TARGETS[::-1]:
            yield "models", m, d, c, d
    for d, e in interventions():
        for m in MODELS:
            yield "history", m, d, m, e
        for m in TARGETS:
            yield "interaction", m, d, "swiglu", e
        for baseline in ("power", "affine"):
            yield "interaction", "liquid", d, baseline, e


def compare(data, t, kind, a, d, b, e, g, metric):
    def value(design, m, s):
        def get(grid):
            return data[t, design, grid, m, s][metric]

        return get("longer") - get("ordinary") if g == "change" else get(g)

    def score(design, m, s):
        if kind == "interaction":
            return value(design, a, s) - value(design, b, s)
        return value(design, m, s)

    x = [score(d, a, s) for s in SEEDS]
    y = [score(e, b, s) for s in SEEDS]
    passed = sum(
        all(
            data[t, design, q, m, s]["passed"]
            for q, m, design in product(GRIDS, {a, b}, {d, e})
        )
        for s in SEEDS
    )
    return dict(
        task=t,
        kind=kind,
        model=a,
        previous=d[0],
        view=d[1],
        goal=d[2],
        control=b,
        other_previous=e[0],
        other_view=e[1],
        grid=g,
        metric=metric,
        target=fmean(x),
        reference=fmean(y),
        **statistics([v - u for u, v in zip(x, y, strict=True)], passed),
    )


def direction(r):
    b = r["benefit"]
    winners = r["wins"] if b > 0 else r["n"] - r["wins"] - r["ties"]
    minimum = LOSSES[r["metric"]]
    if r["kind"] != "interaction":
        minimum = max(minimum, 0.1 * abs(max(r["target"], r["reference"])))
    if (
        r["qualified"] != r["n"]
        or r["p_holm"] > 0.05
        or winners <= r["n"] / 2
        or abs(b) < minimum
        or (r["low"] if b > 0 else -r["high"]) <= 0
    ):
        return 0
    return 1 if b > 0 else -1


def main():
    data = collect()
    means = []
    for t, d, g, m in product(TASKS, DESIGNS, GRIDS, MODELS + REFERENCES):
        items = [data[t, d, g, m, s] for s in SEEDS]
        means.append(
            dict(
                task=t,
                previous=d[0],
                view=d[1],
                goal=d[2],
                grid=g,
                model=m,
                n=len(items),
                passed=sum(r["passed"] for r in items),
                **{k: fmean(r[k] for r in items) for k in items[0] if k != "passed"},
            )
        )
    family = [
        (t, *spec, g, h)
        for t, spec, g, h in product(TASKS, panel(), (*GRIDS, "change"), LOSSES)
    ]
    require(len(family) == len(set(family)) == 20700, "Unexpected family")
    table = [compare(data, *args) for args in family]
    holm(table)
    for r in table:
        r["direction"] = direction(r)
    write_csv(OUT / "pause_means.csv", means)
    write_csv(OUT / "pause_contrasts.csv", table)
    print(len(table), sum(abs(r["direction"]) for r in table))


if __name__ == "__main__":
    main()
