"""Test the effect of time alone with all earlier measurements and commands at zero."""

from itertools import combinations, product
from statistics import fmean
import math
import re

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.inversion_contrasts import SEEDS, contrast
from scripts.rest_transfer import TASKS, BLOCKS, GRID, VIEWS, MODELS, SOURCES
from scripts.sweep_audit import OUT, ROOT, file_hash, load


def tags(model):
    return (
        VIEWS + tuple(f"cache{m}" for m in range(1, 15)) if model == "swiglu" else VIEWS
    )


def verified(out, module, study, sources):
    name = module + "_" + study[-1]
    receipt = load(out / (name + "_receipt.json"))
    plan = load(out / study / "plan.json")
    file = out / (name + "_scores.csv")
    seeds = BLOCKS[study]
    require(
        receipt["study"] == plan["identity"]
        and list(seeds) == plan["config"]["seeds"]
        and receipt["sources"]
        == {s + ".py": file_hash(ROOT / f"scripts/{s}.py") for s in sources}
        and receipt["scores"] == file_hash(file),
        "Changed source",
    )
    raw = {f"{t}_{s}.npz" for t, s in product(TASKS, seeds)}
    for r in receipt["runs"]:
        require(
            r["raw"] in raw
            and 0 < r["seconds"] < math.inf
            and re.fullmatch("[0-9a-f]{64}", r["sha256"]),
            "Bad arrays",
        )
        raw.remove(r["raw"])
    require(not raw, "Missing arrays")
    pending = {
        (t, m, s, v, g)
        for t, m, s, g in product(TASKS, MODELS, seeds, GRID)
        for v in tags(m)
    }
    previous = {k: r for k, r in rows(out / ("inversion_" + study[-1] + "_scores.csv"))}
    fits = dict(rows(out / study / "report/trials.csv"))
    truth = {}
    for key, r in rows(file):
        t, m, s = key
        v, g = r["view"], r["grid"]
        item = (*key, v, g)
        require(
            item in pending
            and fits[key]["status"] == "ok"
            and fits[key]["trial"] == r["trial"]
            and int(r["passed"]) == int(fits[key]["id_ok"] == "True")
            and r["weights"] == previous[key]["weights"]
            and re.fullmatch("[0-9a-f]{64}", r["weights"]),
            "Mismatched checkpoint",
        )
        pending.remove(item)
        z = {
            a: float(r[a])
            for a in (
                "inverted",
                "ties",
                "gap",
                "actual",
                "gap_rmse",
                "rmse",
                "shift",
                "changed",
            )
        }
        require(
            all(math.isfinite(x) for x in z.values())
            and truth.setdefault((t, s, g), z["actual"]) == z["actual"] > 0
            and 0 <= z["ties"] <= z["inverted"] <= 1
            and 0 <= z["changed"] <= 1
            and min(z["shift"], z["rmse"], z["gap_rmse"]) >= 0
            and (v != "empty" or z["changed"] == z["shift"] == 0),
            "Invalid outcomes",
        )
        yield item, z | dict(passed=int(r["passed"]))
    require(not pending, "Missing outcome")


def attention_pairs():
    for k in (1, 2, 4, 8):
        for i in range(16):
            if not i & k:
                yield i, i | k
    yield from ((0, 3), (0, 12), (3, 15), (12, 15), (3, 12))


def panel():
    def cache(i):
        return {0: "long", 15: "ordinary"}.get(i, f"cache{i}")

    for t in TASKS:
        for m in MODELS:
            yield "threshold", t, m, "long", "short_inverted", t, m, "long", "tenth"
        for metric in ("inverted", "gap_rmse"):
            key = "short_" + metric
            for m in MODELS:
                for a in VIEWS:
                    yield "query", t, m, a, key, t, m, a, "long_" + metric
                for g, (a, b) in product(GRID, combinations(VIEWS, 2)):
                    k = g + "_" + metric
                    yield "history", t, m, a, k, t, m, b, k
            for m, n in combinations(MODELS, 2):
                yield "models", t, m, "long", key, t, n, "long", key
            for i, j in attention_pairs():
                yield (
                    "attention",
                    t,
                    "swiglu",
                    cache(i),
                    key,
                    t,
                    "swiglu",
                    cache(j),
                    key,
                )


def direction(r):
    d = r["benefit"]
    minimum = 0.001 if r["metric"].endswith("rmse") else 0.02
    if r["kind"] != "threshold":
        minimum = max(minimum, 0.1 * max(r["target"], r["reference"]))
    wins = r["wins"] if d > 0 else r["n"] - r["wins"] - r["ties"]
    if (
        r["qualified"] != r["n"]
        or r["p_holm"] > 0.05
        or wins <= r["n"] / 2
        or abs(d) < minimum
        or (r["low"] if d > 0 else -r["high"]) <= 0
    ):
        return 0
    return 1 if d > 0 else -1


def main():
    data = {}
    for study in BLOCKS:
        for (t, m, s, v, g), a in verified(OUT, "rest", study, SOURCES):
            q = data.setdefault((t, m, s, v), dict(passed=a.pop("passed")))
            q.update({g + "_" + k: x for k, x in a.items()})
    means = []
    for t, m in product(TASKS, MODELS):
        for v in tags(m):
            part = [data[t, m, s, v] for s in SEEDS]
            means.append(
                dict(
                    task=t,
                    model=m,
                    view=v,
                    n=len(part),
                    passed=sum(a["passed"] for a in part),
                    **{k: fmean(a[k] for a in part) for k in part[0] if k != "passed"},
                )
            )
    specs = list(panel())
    require(len(specs) == len(set(specs)) == 2856, "Bad analysis plan")
    tests = [contrast(data, *q) for q in specs]
    holm(tests)
    for row in tests:
        row["direction"] = direction(row)
    write_csv(OUT / "rest_means.csv", means)
    write_csv(OUT / "rest_contrasts.csv", tests)
    print(len(tests), sum(abs(r["direction"]) for r in tests))


if __name__ == "__main__":
    main()
