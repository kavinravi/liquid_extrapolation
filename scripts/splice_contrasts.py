"""Paired effects of changing the incoming state and the query representation."""

from itertools import product, combinations
import math
import re
from statistics import fmean

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.orbit_contrasts import statistics
from scripts.pause_contrasts import LOSSES, direction, SEEDS
from scripts.splice_transfer import ARMS, MODELS, TASKS, GRIDS, SOURCES, BLOCKS
from scripts.sweep_audit import OUT, ROOT, load, file_hash


def verified(out, module, study, sources):
    name = f"{module}_{study[-1]}"
    receipt = load(out / f"{name}_receipt.json")
    plan = load(out / study / "plan.json")
    table = out / f"{name}_scores.csv"
    seeds = BLOCKS[study]
    require(
        receipt["study"] == plan["identity"]
        and plan["config"]["seeds"] == list(seeds)
        and receipt["sources"]
        == {s + ".py": file_hash(ROOT / f"scripts/{s}.py") for s in sources}
        and receipt["scores"] == file_hash(table),
        "Changed splice study",
    )
    files = {f"{t}_{s}.npz" for t, s in product(TASKS, seeds)}
    for run in receipt["runs"]:
        require(
            run["raw"] in files
            and 0 < run["seconds"] < math.inf
            and re.fullmatch("[0-9a-f]{64}", run["sha256"]),
            "Invalid raw entry",
        )
        files.remove(run["raw"])
    require(not files, "Missing raw data")
    trials = dict(rows(out / study / "report/trials.csv"))
    pending = set(product(TASKS, seeds, ARMS, GRIDS))
    weights = {}
    labels = {}
    for key, r in rows(table):
        t, m, s = key
        item = t, s, (m, r["view"]), r["grid"]
        trial = trials[key]
        require(
            item in pending
            and trial["study_id"] == receipt["study"]
            and trial["trial"] == r["trial"]
            and trial["status"] == "ok"
            and trial["attempt"] == "1"
            and int(r["passed"]) == int(trial["id_ok"] == "True")
            and re.fullmatch("[0-9a-f]{64}", r["weights"])
            and weights.setdefault(key, r["weights"]) == r["weights"],
            "Unexpected source fit",
        )
        pending.remove(item)
        z = {k: float(r[k]) for k in (*LOSSES, "oracle", "opportunity")}
        outcomes = z["oracle"], z["opportunity"]
        require(
            all(0 <= v < math.inf for v in z.values())
            and z["wrong"] <= 1
            and z["regret"] <= z["opportunity"] + 1e-12
            and labels.setdefault((t, s, r["grid"]), outcomes) == outcomes,
            "Changed problem",
        )
        yield item, z | dict(passed=int(r["passed"]))
    require(not pending, "Missing scores")


def comparisons():
    for a, b in combinations(ARMS, 2):
        if a[0] == b[0] or a[1] == b[1]:
            yield "paired", a, b
    for m in MODELS[1:]:
        yield "interaction", (m, "measured"), (m, "context")


def compare(data, task, kind, a, b, g, metric):
    def loss(arm, seed):
        def at(grid):
            return data[task, seed, arm, grid][metric]

        return at("longer") - at("ordinary") if g == "change" else at(g)

    def effect(arm, seed):
        v = loss(arm, seed)
        if kind == "interaction":
            # Benefit of switching to the split state at a fixed query context.
            alternative = "state" if arm == a else "split"
            return loss((arm[0], alternative), seed) - v
        return v

    x, y = ([effect(arm, s) for s in SEEDS] for arm in (a, b))
    passed = sum(
        all(data[task, s, arm, h]["passed"] for arm, h in product((a, b), GRIDS))
        for s in SEEDS
    )
    return dict(
        task=task,
        kind=kind,
        model=a[0],
        view=a[1],
        control=b[0],
        other_view=b[1],
        grid=g,
        metric=metric,
        target=fmean(x),
        reference=fmean(y),
        **statistics([v - u for u, v in zip(x, y, strict=True)], passed),
    )


def main():
    data = dict(
        item for study in BLOCKS for item in verified(OUT, "splice", study, SOURCES)
    )
    means = []
    for task, arm, g in product(TASKS, ARMS, GRIDS):
        group = [data[task, s, arm, g] for s in SEEDS]
        means.append(
            dict(
                task=task,
                model=arm[0],
                view=arm[1],
                grid=g,
                n=len(group),
                passed=sum(r["passed"] for r in group),
                **{k: fmean(r[k] for r in group) for k in group[0] if k != "passed"},
            )
        )
    family = [
        (t, *pair, g, m)
        for t, pair, g, m in product(TASKS, comparisons(), (*GRIDS, "change"), LOSSES)
    ]
    require(len(family) == len(set(family)) == 3780, "Wrong family")
    table = [compare(data, *args) for args in family]
    holm(table)
    for r in table:
        r["direction"] = direction(r)
    write_csv(OUT / "splice_means.csv", means)
    write_csv(OUT / "splice_contrasts.csv", table)
    print(len(table), sum(abs(r["direction"]) for r in table))


if __name__ == "__main__":
    main()
