"""Can ordinary-length queries reverse the response to a setting after longer holds?"""

from itertools import combinations, product
import math
import re
from statistics import fmean

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.inversion_transfer import BLOCKS, MODELS, TASK_NAMES, VIEWS, SOURCES
from scripts.orbit_contrasts import statistics
from scripts.sweep_audit import OUT, ROOT, file_hash, load

SEEDS = sum(BLOCKS.values(), ())
PAIRS = tuple(
    (TASK_NAMES[i], TASK_NAMES[j]) for i, j in ((3, 5), (9, 11), (13, 17), (13, 12))
)
FLOORS = {"average": 0.5, "either": 1, "sorted_average": 0.5, "sorted_either": 1}
VIOLATIONS = ("short_inverted", "long_inverted")


def verified(out, module, study, sources):
    name = f"{module}_{study[-1]}"
    receipt = load(out / f"{name}_receipt.json")
    table = out / f"{name}_scores.csv"
    plan = load(out / study / "plan.json")
    seeds = BLOCKS[study]
    require(
        receipt["study"] == plan["identity"]
        and receipt["sources"]
        == {s + ".py": file_hash(ROOT / f"scripts/{s}.py") for s in sources}
        and receipt["scores"] == file_hash(table)
        and list(seeds) == plan["config"]["seeds"],
        "Changed study",
    )
    raw = {f"{t}_{s}.npz" for t, s in product(TASK_NAMES, seeds)}
    for r in receipt["runs"]:
        require(
            r["raw"] in raw
            and re.fullmatch("[a-f0-9]{64}", r["sha256"])
            and 0 < r["seconds"] < math.inf,
            "Invalid array",
        )
        raw.remove(r["raw"])
    require(not raw, "Missing predictions")
    pending = set(product(TASK_NAMES, MODELS, seeds, VIEWS))
    trials = dict(rows(out / study / "report/trials.csv"))
    weights, labels = {}, {}
    for key, row in rows(table):
        t, m, s = key
        v = row["view"]
        q = (*key, v)
        trial = trials[key]
        require(
            q in pending
            and trial["status"] == "ok"
            and trial["attempt"] == "1"
            and trial["trial"] == row["trial"]
            and trial["study_id"] == receipt["study"]
            and int(row["passed"]) == int(trial["id_ok"] == "True")
            and re.fullmatch("[a-f0-9]{64}", row["weights"])
            and weights.setdefault(key, row["weights"]) == row["weights"],
            "Changed checkpoint",
        )
        pending.remove(q)
        z = {
            a: float(b)
            for a, b in row.items()
            if a not in ("model", "seed", "view", "task", "weights", "trial")
        }
        require(
            all(math.isfinite(b) for b in z.values())
            and all(
                -1e-12 <= z[x] <= 1 + 1e-12 for x in (*VIOLATIONS, *FLOORS, "mass")
            ),
            "Invalid score",
        )
        for a in ("short", "long"):
            require(
                0 < z[a + "_minimum"] <= z[a + "_separation"]
                and 0 <= z[a + "_equal"] <= z[a + "_inverted"],
                "Invalid order",
            )
        for a in ("", "sorted_"):
            require(
                z[a + "average"]
                <= z[a + "either"] + 1e-12
                <= 2 * z[a + "average"] + 2e-12,
                "Impossible risk",
            )
        for k in (
            "mass",
            "short_minimum",
            "short_separation",
            "long_minimum",
            "long_separation",
        ):
            require(
                labels.setdefault((t, s, "long" if v == "split" else v, k), z[k])
                == z[k],
                "Different physical problems",
            )
        yield q, z
    require(not pending, "Incomplete study")


def panel():
    for t, m in product(TASK_NAMES, MODELS):
        for (v, w), k in product(combinations(VIEWS, 2), VIOLATIONS):
            yield "history", t, m, v, k, t, m, w, k
        for v in VIEWS:
            yield "query", t, m, v, VIOLATIONS[0], t, m, v, VIOLATIONS[1]
            for k in FLOORS:
                yield "floor", t, m, v, k, t, m, v, "mass"
        yield "threshold", t, m, "long", VIOLATIONS[0], t, m, "long", "tenth"
    for t, (m, b) in product(TASK_NAMES, combinations(MODELS, 2)):
        yield "models", t, m, "long", VIOLATIONS[0], t, b, "long", VIOLATIONS[0]
    for (t, u), m, k in product(PAIRS, MODELS, ("reading", "interaction")):
        yield k, t, m, "long", VIOLATIONS[0], u, m, "long", VIOLATIONS[0]


def contrast(data, kind, t, m, v, k, u, b, w, z):
    def get(task, model, seed, view, metric):
        a = data[task, model, seed, view]
        if metric == "tenth":
            return 0.1
        if metric == "mass":
            return FLOORS[k] * a[metric]
        base = (
            data[task, model, seed, "ordinary"][metric] if kind == "interaction" else 0
        )
        return a[metric] - base

    x = [get(t, m, s, v, k) for s in SEEDS]
    y = [get(u, b, s, w, z) for s in SEEDS]
    passed = sum(
        data[t, m, s, v]["passed"] and data[u, b, s, w]["passed"] for s in SEEDS
    )
    return dict(
        kind=kind,
        task=t,
        model=m,
        view=v,
        metric=k,
        other_task=u,
        control=b,
        other_view=w,
        other_metric=z,
        target=fmean(x),
        reference=fmean(y),
        **statistics([j - i for i, j in zip(x, y, strict=True)], int(passed)),
    )


def direction(r):
    d = r["benefit"]
    n = r["n"]
    winners = r["wins"] if d > 0 else n - r["ties"] - r["wins"]
    minimum = 0.002 if r["kind"] == "floor" else 0.02
    if r["kind"] not in ("interaction", "threshold"):
        minimum = max(minimum, 0.10 * max(abs(r["target"]), abs(r["reference"])))
    if (
        r["qualified"] != n
        or winners <= n / 2
        or r["p_holm"] > 0.05
        or abs(d) < minimum
        or (r["low"] if d > 0 else -r["high"]) <= 0
    ):
        return 0
    return 1 if d > 0 else -1


def main():
    data = dict(item for s in BLOCKS for item in verified(OUT, "inversion", s, SOURCES))
    means = []
    for t, m, v in product(TASK_NAMES, MODELS, VIEWS):
        g = [data[t, m, s, v] for s in SEEDS]
        means.append(
            dict(
                task=t,
                model=m,
                view=v,
                n=len(g),
                passed=sum(r["passed"] for r in g),
                **{k: fmean(r[k] for r in g) for k in g[0] if k != "passed"},
            )
        )
    family = list(panel())
    require(len(family) == len(set(family)) == 5320, "Wrong test count")
    tests = [contrast(data, *pair) for pair in family]
    holm(tests)
    for r in tests:
        r["direction"] = direction(r)
    write_csv(OUT / "inversion_means.csv", means)
    write_csv(OUT / "inversion_contrasts.csv", tests)
    print(len(tests), sum(abs(r["direction"]) for r in tests))


if __name__ == "__main__":
    main()
