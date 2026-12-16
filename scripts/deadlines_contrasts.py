"""Compare rankings under identical present and short-horizon readings."""

from itertools import product, combinations
from statistics import fmean
import math
import re

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.deadlines import TASKS, GRIDS
from scripts.deadlines_transfer import BLOCKS, SOURCES
from scripts.exposure_contrasts import rows
from scripts.orbit_contrasts import statistics
from scripts.response_filters import ARMS
from scripts.sweep_audit import ROOT, OUT, load, file_hash

SEEDS = sum(BLOCKS.values(), ())
RATES = ("wrong", "reverse", "stable", "either")
METRICS = (*RATES, "regret", "rmse", "distance")
FLOORS = dict.fromkeys(RATES, 0.5) | dict(distance=1.0)


def verified(out, module, study, source_files):
    name = f"{module}_{study[-1]}"
    summary = load(out / f"{name}_receipt.json")
    plan = load(out / study / "plan.json")
    file = out / f"{name}_scores.csv"
    methods = plan["config"]["models"]
    seeds = BLOCKS[study]
    require(
        list(seeds) == plan["config"]["seeds"]
        and len(methods) == 8
        and summary["study"] == plan["identity"]
        and summary["scores"] == file_hash(file)
        and summary["sources"]
        == {s + ".py": file_hash(ROOT / f"scripts/{s}.py") for s in source_files},
        "Invalid source study",
    )
    expected = {f"{t}_{s}.npz" for t, s in product(TASKS, seeds)}
    for r in summary["runs"]:
        require(
            r["raw"] in expected
            and re.fullmatch("[0-9a-f]{64}", r["sha256"])
            and 0 < r["seconds"] < math.inf,
            "Unexpected raw data",
        )
        expected.remove(r["raw"])
    require(not expected, "Missing raw inputs")
    fits = dict(rows(out / study / "report/trials.csv"))
    pending = set(product(TASKS, methods, seeds, (0, 1), GRIDS))
    weights = {}
    for key, r in rows(file):
        trial = fits[key]
        item = (*key, int(r["tail"]), r["grid"])
        require(
            item in pending
            and r["trial"] == trial["trial"]
            and trial["status"] == "ok"
            and trial["attempt"] == "1"
            and trial["study_id"] == summary["study"]
            and int(r["passed"]) == int(trial["id_ok"] == "True")
            and re.fullmatch("[0-9a-f]{64}", r["weights"])
            and weights.setdefault(key, r["weights"]) == r["weights"],
            "Changed trial",
        )
        pending.remove(item)
        yield r
    require(not pending, "Incomplete scoring")


def collect():
    models = tuple(load(OUT / "chain_a/plan.json")["config"]["models"]) + ARMS
    pending = set(product(TASKS, (0, 1), models, GRIDS, SEEDS))
    seen, banks, sizes = {}, {}, {}

    def add(r):
        name, t, m, g, s = (
            r["task"],
            int(r["tail"]),
            r["model"],
            r["grid"],
            int(r["seed"]),
        )
        item = (name, t, m, g, s)
        v = {k: float(r[k]) for k in (*METRICS, "size")}
        require(
            item in pending
            and re.fullmatch("[0-9a-f]{64}", r["bank"])
            and banks.setdefault((name, s), r["bank"]) == r["bank"],
            "Different training banks",
        )
        pending.remove(item)
        require(
            all(math.isfinite(x) and x >= 0 for x in v.values())
            and all(v[f] <= 1 for f in RATES)
            and v["wrong"] == (v["reverse"] + v["stable"]) / 2
            and v["either"] >= max(v["reverse"], v["stable"])
            and 0 < v["size"]
            and v["regret"] <= v["size"] + 1e-12
            and math.isclose(
                sizes.setdefault((name, t, s, g == "ordinary"), v["size"]),
                v["size"],
                rel_tol=1e-11,
                abs_tol=1e-12,
            ),
            "Inconsistent scores",
        )
        seen[item] = v | dict(passed=int(r["passed"]))

    for study in BLOCKS:
        for r in verified(OUT, "deadlines", study, SOURCES):
            add(r)
    for _, r in rows(OUT / "deadlines_controls.csv"):
        require(r["model"] in ARMS and r["passed"] == "1", "Unknown reference")
        add(r)
    require(not pending, "Missing scores")
    return seen, models


def comparisons(models):
    for m, g, loss in product(models, GRIDS, FLOORS):
        yield m, g, "threshold", g, loss
    for m, loss in product(models, METRICS):
        yield m, "longer", m, "equal", loss
    for (a, b), g, loss in product(
        combinations(models, 2), (*GRIDS, "change"), METRICS
    ):
        yield a, g, b, g, loss


def comparison(data, t, k, a, g, b, h, loss):
    def values(m, grid):
        if m == "threshold":
            return [FLOORS[loss]] * len(SEEDS)

        def read(s, when):
            return data[t, k, m, when, s][loss]

        return [
            read(s, "longer") - read(s, "ordinary")
            if grid == "change"
            else read(s, grid)
            for s in SEEDS
        ]

    x = values(a, g)
    y = values(b, h)
    q = sum(
        all(
            data[t, k, m, r, s]["passed"]
            for m in {a, b}
            if m != "threshold"
            for r in GRIDS
        )
        for s in SEEDS
    )
    return dict(
        task=t,
        tail=k,
        model=a,
        grid=g,
        control=b,
        other_grid=h,
        metric=loss,
        target=fmean(x),
        reference=fmean(y),
        **statistics([v - u for u, v in zip(x, y, strict=True)], q),
    )


def direction(r):
    b = r["benefit"]
    loss = r["metric"]
    wins = r["wins"] if b > 0 else r["n"] - r["wins"] - r["ties"]
    minimum = 0.05
    if loss not in RATES:
        minimum = max(
            0.1 * abs(max(r["target"], r["reference"])),
            dict(distance=0.1, regret=0.0005, rmse=0.001)[loss],
        )
    if (
        r["qualified"] != r["n"]
        or r["p_holm"] > 0.05
        or wins <= r["n"] / 2
        or abs(b) < minimum
        or (r["low"] if b > 0 else -r["high"]) <= 0
    ):
        return 0
    return 1 if b > 0 else -1


def main():
    data, models = collect()
    means = []
    for task, t, m, g in product(TASKS, (0, 1), models, GRIDS):
        group = [data[task, t, m, g, s] for s in SEEDS]
        means.append(
            dict(
                task=task,
                tail=t,
                model=m,
                grid=g,
                n=len(group),
                passed=sum(r["passed"] for r in group),
                **{k: fmean(r[k] for r in group) for k in (*METRICS, "size")},
            )
        )
    family = [
        (task, t, *spec)
        for task, t, spec in product(TASKS, (0, 1), comparisons(models))
    ]
    require(len(family) == len(set(family)) == 8880, "Wrong comparison family")
    table = [comparison(data, *args) for args in family]
    holm(table)
    for r in table:
        r["direction"] = direction(r)
    write_csv(OUT / "deadlines_means.csv", means)
    write_csv(OUT / "deadlines_contrasts.csv", table)
    print(len(table), sum(abs(r["direction"]) for r in table))


if __name__ == "__main__":
    main()
