"""Compare two grafts against both ways of spending the same approximate training time."""

from itertools import product
import json
from pathlib import Path
from statistics import fmean, median

from budgets import STREAMS
from harness.plan import digest
from harness.storage import require
from scripts import budget_inputs
from scripts.budget_inputs import BUDGETS, CONTROLS, checked_models
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.held_summary import plant, PLANT_GRIDS
from scripts.schedule_contrasts import (
    SEEDS,
    TASKS,
    MEASURES,
    LAWS,
    GRIDS,
    direction,
    compare,
)
from scripts.sweep_summary import OUT
from study.run import file_hash

INTERACTIONS = ("longer", "margin", "regret_longer", "regret_margin")


def verify_receipt():
    studies = {}
    for run in (
        "schedule_confirm_a",
        "schedule_confirm_b",
        *("schedule_budget_" + tag for tag in BUDGETS),
    ):
        folder = OUT / run
        plan = json.loads((folder / "plan.json").read_text())
        keys = [
            r["trial"]
            for (_, model, _), r in rows(folder / "report/trials.csv")
            if model in checked_models(run)
        ]
        studies[run] = dict(study=plan["identity"], trials=digest(sorted(keys)))
    receipt = json.loads((OUT / "budget_inputs.json").read_text())
    require(
        receipt
        == dict(
            source=file_hash(Path(budget_inputs.__file__)),
            checked=1280,
            studies=studies,
        ),
        "Unverified inputs",
    )


def collect():
    verify_receipt()
    data = {}
    expected = None
    for name, seeds in zip(
        ("schedule_confirm_a", "schedule_confirm_b"),
        (SEEDS[:16], SEEDS[16:]),
        strict=True,
    ):
        cfg, fit = plant(name)
        require(
            tuple(cfg["tasks"]) == TASKS and tuple(cfg["seeds"]) == seeds,
            "Changed controls",
        )
        expected = expected or cfg
        require(
            cfg["training"] == expected["training"]
            and cfg["models"] == expected["models"],
            "Changed training",
        )
        data.update(
            {key: r for key, r in fit.items() if key[1] in checked_models(name)}
        )
    for tag, (_, steps) in BUDGETS.items():
        cfg, fit = plant("schedule_budget_" + tag)
        require(
            cfg["models"] == {k: expected["models"][k] for k in CONTROLS}
            and tuple(cfg["seeds"]) == SEEDS
            and cfg["tasks"]
            == [t.replace("schedule_", p + "_", 1) for t in TASKS for p in STREAMS]
            and cfg["training"] == expected["training"] | dict(steps=steps)
            and all(
                cfg[k] == expected[k] for k in ("eval_batch", "eval_size", "case_seed")
            ),
            "Changed extra training",
        )
        for (task, model, seed), value in fit.items():
            arm, design = task.split("_", 1)
            key = "schedule_" + design
            original = data[key, model, seed]
            fields = [
                "params",
                *("scale_" + k for k in PLANT_GRIDS),
                *("span_" + k for k in GRIDS),
            ]
            require(
                all(value[k] == original[k] for k in fields),
                "Unpaired outcomes or parameters",
            )
            data[key, f"{model}_{arm}_{tag}", seed] = value
    require(len(data) == 3840, "Incomplete budgets")
    return data


def pairs():
    for (tag, (graft, _)), control in product(BUDGETS.items(), CONTROLS):
        repeat, fresh = (f"{control}_{arm}_{tag}" for arm in STREAMS)
        for model in (repeat, fresh):
            yield graft, model, True
            yield model, control, False
        yield fresh, repeat, False


def comparisons():
    for a, b, match in pairs():
        for task, metric in product(TASKS, MEASURES):
            yield task, "", a, b, metric
        if match:
            for law, metric in product(LAWS, INTERACTIONS):
                prefix = "schedule_" + law + "_"
                yield prefix + "hidden", prefix + "visible", a, b, metric
                if law in ("lag", "valve"):
                    yield prefix + "hidden", prefix + "direct", a, b, metric


def timings(data):
    for a, b, match in pairs():
        if not match:
            continue
        for task in ("all", *TASKS):
            block = TASKS if task == "all" else [task]
            x = [data[t, a, s]["train_s"] for t, s in product(block, SEEDS)]
            y = [data[t, b, s]["train_s"] for t, s in product(block, SEEDS)]
            require(min(*x, *y) > 0, "Missing time")
            rat = [j / i for i, j in zip(x, y, strict=True)]
            total = fmean(y) / fmean(x)
            yield dict(
                task=task,
                model=a,
                control=b,
                n=len(x),
                graft_s=fmean(x),
                baseline_s=fmean(y),
                ratio=total,
                min_ratio=min(rat),
                median_ratio=median(rat),
                max_ratio=max(rat),
                matched=int(0.85 <= total <= 1.15),
            )


def main():
    data = collect()
    timing = list(timings(data))
    matched = {(r["task"], r["model"], r["control"]): r["matched"] for r in timing}
    keys = list(comparisons())
    require(
        len(keys) == len(set(keys)) == 3192 and len(matched) == 88,
        "Changed comparisons",
    )
    tests = [compare(data, SEEDS, *c) for c in keys]
    holm(tests)
    for r in tests:
        r["direction"] = direction(r)
        a, b = r["model"], r["control"]
        r["matched"] = matched.get((r["task"], a, b), "")
        if r["other"]:
            r["matched"] = min(r["matched"], matched[r["other"], a, b])
    models = sorted({m for _, m, _ in data})
    means = []
    for t, m in product(TASKS, models):
        block = [data[t, m, s] for s in SEEDS]
        means.append(
            dict(
                task=t,
                model=m,
                n=len(block),
                passed=sum(r["passed"] for r in block),
                **{
                    k: fmean(r[k] for r in block)
                    for k in ("params", "ms", "train_s", *MEASURES)
                },
            )
        )
    write_csv(OUT / "budget_means.csv", means)
    write_csv(OUT / "budget_timing.csv", timing)
    write_csv(OUT / "budget_contrasts.csv", tests)
    print(
        len(tests),
        "comparisons",
        sum(r["matched"] for r in timing if r["task"] != "all"),
        "of 80 task times matched",
    )


if __name__ == "__main__":
    main()
