"""Check paired clock edits on the fixed confirmation set."""

import csv
from itertools import product
import json
from statistics import fmean

from harness.storage import require
from scripts import retro_contrasts as retro
from scripts.blend_contrasts import TASKS
from scripts.compare import holm, write_csv
from scripts.hold_summary import process
from scripts.sweep_summary import OUT

GROUPS = ("hold_a", "hold_b")
BASE = "ridge_two_stage_both"
COPIES = {"longer": "equal", "four": "repeat_four", "eight": "repeat_eight"}
METHODS = tuple("two_stage_both_" + k for k in ("duration", "end", "decay", "local"))
FILTERS = (
    "equilibrium",
    "dictionary",
    "filters",
    "filters_noise",
    "unit_gain",
    "unit_gain_noise",
    "moments",
    "posterior",
)


def design():
    _, seeds = retro.design()
    pilot = retro.config("hold_pilot")
    idx = pilot["extra_sources"].index("retrofits/__init__.py")
    pilot["extra_sources"].insert(idx, "notes/retro_confirm.md")
    pilot["extra_sources"][-1] = "notes/hold_confirm.md"
    for name in GROUPS:
        tag = name[-1]
        expected = json.loads(json.dumps(pilot).replace("blend_a", "blend_" + tag))
        group = retro.config("retro_" + tag)["seeds"]
        require(
            retro.config(name)
            == dict(expected, seeds=group, case_seed=149801, eval_size=512),
            "Mismatched hold configuration",
        )
    methods = tuple(pilot["models"])
    require(len(methods) == 35, "Missing hold comparison")
    return methods, seeds


def repetition(task, model, grid, data, seeds):
    metric = grid + "_rmse"
    ref = COPIES[grid] + "_rmse"
    x = [data[task, model, s] for s in seeds]
    y = [data[task, BASE, s] for s in seeds]
    delta = [b[ref] - a[metric] for a, b in zip(x, y, strict=True)]
    passed = sum(a["passed"] and b["passed"] for a, b in zip(x, y, strict=True))
    return retro.equivalence(
        dict(
            task=task,
            model=model,
            control=BASE,
            metric=metric,
            control_metric=ref,
            target=fmean(r[metric] for r in x),
            reference=fmean(r[ref] for r in y),
        ),
        delta,
        passed,
        48,
    )


def filter_comparisons(data, methods, seeds):
    with (OUT / "hold_filters_confirm.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    ref = {(r["task"], r["model"]): r for r in rows}
    require(
        len(ref) == len(rows) == 32 and set(ref) == set(product(TASKS, FILTERS)),
        "Invalid filter panel",
    )
    for task, model, g, filter_name in product(TASKS, methods, COPIES, FILTERS):
        control = ref[task, filter_name]
        group = [data[task, model, s] for s in seeds]
        for k in ("zero", "floor"):
            metric = g + "_" + k
            require(
                int(control["pairs"]) == 256
                and float(control[metric]) == group[0][metric],
                "Mismatched filter cases",
            )
        metric = g + "_rmse"
        limit = float(control[metric])
        yield dict(
            task=task,
            model=model,
            grid=g,
            control=filter_name,
            n=len(group),
            qualified=sum(v["passed"] for v in group),
            wins=sum(v[metric] < limit for v in group),
            target=fmean(v[metric] for v in group),
            reference=limit,
        )


def main():
    methods, seeds = design()
    data = retro.collect(methods, seeds, GROUPS, process)
    family = list(retro.hypotheses(methods))
    require(len(family) == len(set(family)) == 7910, "Changed hold family")
    table = [
        retro.contrast(task, *case, data, seeds)
        for task, case in product(TASKS, family)
    ]
    holm(table)
    for r in table:
        r["direction"] = retro.decision(r)
    similar = [
        repetition(task, m, g, data, seeds)
        for task, m, g in product(TASKS, METHODS, COPIES)
    ]
    filters = list(filter_comparisons(data, methods, seeds))
    require(
        len(table) == 31640 and len(similar) == 48 and len(filters) == 3360,
        "Missing contrasts",
    )
    write_csv(OUT / "hold_fits.csv", list(data.values()))
    write_csv(OUT / "hold_means.csv", list(retro.means(data, methods, seeds)))
    write_csv(OUT / "hold_contrasts.csv", table)
    write_csv(OUT / "hold_equivalence.csv", similar)
    write_csv(OUT / "hold_filters.csv", filters)
    print(
        len(table),
        "tests",
        sum(abs(r["direction"]) for r in table),
        "decisions",
        sum(r["equivalent"] for r in similar),
        "equivalences",
    )


if __name__ == "__main__":
    main()
