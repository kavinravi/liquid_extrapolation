"""Apply the joint extrapolation and training-time criteria to both extra budgets."""

import csv
from itertools import product

from budgets import STREAMS
from harness.storage import require
from scripts.budget_inputs import BUDGETS, CONTROLS
from scripts.compare import write_csv
from scripts.schedule_contrasts import TASKS
from scripts.sweep_summary import OUT

QUESTIONS = {
    "forecast": ("longer", "margin"),
    "decision": ("regret_longer", "regret_margin"),
}


def decide(rows):
    require(
        len(rows) == len(STREAMS) * 2
        and len({(r["control"], r["metric"]) for r in rows}) == len(rows),
        "Unpaired tests",
    )
    signs = [int(r["direction"]) for r in rows]
    match = all(int(r["matched"]) == 1 for r in rows)
    better = all(s == 1 for s in signs)
    worse = all(s == -1 for s in signs)
    return dict(
        wins=signs.count(1),
        losses=signs.count(-1),
        matched=int(match),
        advantage=int(better),
        reverse=int(worse),
        matched_advantage=int(match and better),
        matched_reverse=int(match and worse),
    )


def main():
    with (OUT / "budget_contrasts.csv").open() as f:
        tests = {
            (r["task"], r["model"], r["control"], r["metric"]): r
            for r in csv.DictReader(f)
            if not r["other"]
        }
    require(len(tests) == 3000, "Changed comparison family")
    rows = []
    for task, (tag, (model, steps)), kind, control in product(
        TASKS, BUDGETS.items(), QUESTIONS, CONTROLS
    ):
        pairs = [
            tests[task, model, f"{control}_{arm}_{tag}", k]
            for arm, k in product(STREAMS, QUESTIONS[kind])
        ]
        rows.append(
            dict(task=task, model=model, baseline=control, steps=steps, measure=kind)
            | decide(pairs)
        )
    write_csv(OUT / "budget_outcomes.csv", rows)
    print(
        len(rows),
        "joint comparisons,",
        sum(r["matched_advantage"] for r in rows),
        "advantages with both training times matched",
    )


if __name__ == "__main__":
    main()
