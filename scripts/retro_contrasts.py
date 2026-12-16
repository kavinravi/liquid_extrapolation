"""Locked paired tests for adaptations on the remaining frozen Transformers."""

import json
from itertools import combinations, product
from statistics import fmean, stdev

from scipy.stats import t

from harness.storage import require
from scripts.blend_contrasts import BLOCKS, TASKS
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.orbit_contrasts import statistics
from scripts.retro_summary import ALL, LONG, process
from scripts.sweep_summary import OUT
from src.pilot import ROOT

FLOORS = ("longer", "difference", "rates", "four", "eight")
METRICS = tuple(g + "_rmse" for g in ("id", "mild", *FLOORS)) + tuple(
    g + "_" + k for g, k in product(LONG, ("growth", "discrepancy"))
)
SIMILAR = tuple(
    ("raw_liquid", "raw_" + k)
    for k in ("linear", "swiglu", "gru", "affine", "fixed", "stages")
) + (("raw_liquid", "end"), ("end_liquid", "end"))


def config(name):
    return json.loads((ROOT / "configs" / f"{name}.json").read_text())


def design():
    pilot = config("retro_pilot")
    for m in ("smooth", "end_affine", "end_gru", "end_fixed", "end_stages"):
        del pilot["models"][m]
    pilot["extra_sources"].append("notes/retro_confirm.md")
    methods = tuple(pilot["models"])
    seeds = []
    for src, draws in BLOCKS.items():
        group = [s for s in draws if s not in pilot["seeds"]]
        expected = json.loads(json.dumps(pilot).replace("blend_a", src))
        actual = config("retro_" + src[-1])
        require(
            actual == dict(expected, seeds=group, case_seed=149801, eval_size=512),
            "Changed adaptation design",
        )
        seeds.extend(group)
    require(len(set(seeds)) == 24 and len(methods) == 22, "Wrong pair count")
    return methods, tuple(seeds)


def collect(methods, seeds, groups=("retro_a", "retro_b"), check=process):
    data, levels = {}, {}
    for name in groups:
        check(name)
        for key, v in rows(OUT / name / "fits.csv"):
            task, model, seed = key
            require(key not in data, "Duplicate trial")
            r = dict(task=task, model=model, seed=seed)
            for k, value in v.items():
                if k not in r:
                    r[k] = (
                        int(value)
                        if k == "passed" or k.endswith("_beats_bound")
                        else float(value)
                    )
            for g, k in product(ALL, ("floor", "zero")):
                level = r[g + "_" + k]
                require(
                    levels.setdefault((task, g, k), level) == level,
                    "Unpaired test bank",
                )
            for g in LONG:
                r[g + "_growth"] = r[g + "_rmse"] - r["id_rmse"]
            data[key] = r
    require(set(data) == set(product(TASKS, methods, seeds)), "Unpaired trials")
    return data


def hypotheses(methods):
    for a, b in combinations(methods, 2):
        for k in METRICS:
            yield a, b, k
    for a, g in product(methods, FLOORS):
        yield a, "floor", g + "_rmse"


def contrast(task, a, b, metric, data, seeds, similarity=False):
    x = [data[task, a, s] for s in seeds]
    y = x if b == "floor" else [data[task, b, s] for s in seeds]
    ref = metric.removesuffix("rmse") + "floor" if b == "floor" else metric
    delta = [j[ref] - i[metric] for i, j in zip(x, y, strict=True)]
    passed = sum(i["passed"] and j["passed"] for i, j in zip(x, y, strict=True))
    result = dict(
        task=task,
        model=a,
        control=b,
        metric=metric,
        target=fmean(i[metric] for i in x),
        reference=fmean(j[ref] for j in y),
    )
    if not similarity:
        return result | statistics(delta, passed)
    n = len(delta)
    require(
        n == 24 and metric == "longer_rmse" and (a, b) in SIMILAR,
        "Wrong similarity test",
    )
    return equivalence(result, delta, passed, 32)


def equivalence(result, delta, passed, count):
    n = len(delta)
    require(n == 24 and count in (32, 48) and 0 <= passed <= n, "Wrong interval family")
    half = t.ppf(1 - 0.05 / (2 * count), n - 1) * stdev(delta) / n**0.5
    avg = fmean(delta)
    lo, hi = avg - half, avg + half
    return dict(
        **result,
        n=n,
        qualified=passed,
        benefit=avg,
        low=lo,
        high=hi,
        equivalent=int(passed == n and -0.010 < lo and hi < 0.010),
    )


def decision(r):
    if r["qualified"] != r["n"] or r["p_holm"] > 0.05:
        return 0
    plus = r["benefit"] > 0
    sign = 1 if plus else -1
    worse = r["reference" if plus else "target"]
    votes = r["wins"] if plus else r["n"] - r["ties"] - r["wins"]
    if (
        votes <= r["n"] // 2
        or sign * r["low" if plus else "high"] <= 0
        or abs(r["benefit"]) < max(0.002, 0.1 * abs(worse))
    ):
        return 0
    return sign


def means(data, methods, seeds):
    for task, model in product(TASKS, methods):
        block = [data[task, model, s] for s in seeds]
        result = dict(task=task, model=model, n=len(block))
        for k in block[0]:
            if k not in ("task", "model", "seed"):
                agg = sum if k == "passed" or k.endswith("_beats_bound") else fmean
                result[k] = agg(v[k] for v in block)
        yield result


def main():
    methods, seeds = design()
    data = collect(methods, seeds)
    family = list(hypotheses(methods))
    require(len(family) == len(set(family)) == 3113, "Changed comparisons")
    table = [contrast(law, *case, data, seeds) for law, case in product(TASKS, family)]
    holm(table)
    for r in table:
        r["direction"] = decision(r)
    similar = [
        contrast(law, *pair, "longer_rmse", data, seeds, True)
        for law, pair in product(TASKS, SIMILAR)
    ]
    require(len(table) == 12452 and len(similar) == 32, "Changed families")
    write_csv(OUT / "retro_fits.csv", list(data.values()))
    write_csv(OUT / "retro_means.csv", list(means(data, methods, seeds)))
    write_csv(OUT / "retro_contrasts.csv", table)
    write_csv(OUT / "retro_equivalence.csv", similar)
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
