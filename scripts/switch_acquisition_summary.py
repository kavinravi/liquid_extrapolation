"""Paired comparisons of short adaptive and fixed measurements at matched noisy budgets."""

import csv
import json
import math
from itertools import combinations, product
from statistics import fmean

from harness.storage import require
from scripts import switch_measure as sm
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT
from scripts.switch_acquisition_continuation import LIMIT
from scripts.switch_acquisition_pairs import MATCH, PAIRED, check, manifest
from scripts.switch_acquisition_replication import NAME, PILOT_SEED, SEEDS
from scripts.turn_contrasts import direction
from study.run import file_hash

PANELS = sm.PAIRS | {"dense": sm.DENSE}
METRICS = (
    "probe",
    "clock",
    "short",
    "long",
    "reverse",
    "mixed",
    "chain",
    "far",
    "repeat",
    "zero",
    "measured",
    "generator",
    "sensor",
)
TESTS = ("probe", "margin", "chain", "far")
NOISY = sm.BUDGETS[1:]
SETTINGS = tuple(product(sm.CLOCKS, NOISY, sm.METHODS))
ACTIVE = ("weighted", "active_full")
FIXED = ("fork_full", "path_full", "complete_full")


def read(seed):
    folder = OUT / NAME / str(seed)
    meta = json.loads((folder / "manifest.json").read_text())
    require((meta["design"], meta["seed"]) == (NAME, seed), "Unexpected replication")
    failed = set()
    require((seed in MATCH) == (meta.get("status") == "interrupted"), "Unexpected stop")
    if meta.get("status") == "interrupted":
        original = meta
        law, tau, budget, method, *_ = original["key"]
        failed = {(tau, budget, method, name) for name in (law, MATCH[seed][0])}
        folder = OUT / PAIRED / str(seed)
        meta = manifest(PAIRED, seed)
        require(meta["design"] == PAIRED, "Unexpected continuation")
        check(original, meta)

    def table(k):
        path = folder / (k + ".csv")
        require(file_hash(path) == meta["files"][path.name], "Changed calibration")
        with path.open() as f:
            for r in csv.DictReader(f):
                require(int(r["seed"]) == seed, "Mixed draws")
                yield float(r["clock_sweep"]), int(r["budget"]), r

    queries = {}
    for t, n, r in table("acquisitions"):
        shape = r["shape"]
        key = (t, n, shape, r["system"])
        count = {"triangular": 22, "complete": 484}.get(shape, 52)
        require(
            key not in queries
            and int(r["queries"]) == count
            and int(r["readings"]) == (n or count),
            "Wrong number of measurements",
        )
        queries[key] = r
    require(
        set(queries) == set(product(sm.CLOCKS, sm.BUDGETS, sm.SHAPES, sm.LAWS)),
        "Incomplete acquisitions",
    )
    source = {}
    for t, n, r in table("scores"):
        key = t, n, r["method"], r["system"]
        q = queries[t, n, r["shape"], r["system"]]
        x = {k: float(r[k]) for k in METRICS}
        ok = x["repeat"] < 0.5 * x["zero"]
        require(
            key not in source
            and all(r[k] == v for k, v in q.items())
            and str(ok) == r["id_ok"]
            and all(0 <= v < math.inf for v in x.values())
            and 0 <= float(r["gap"]) <= sm.TOL**2,
            "Invalid calibrated score",
        )
        restarted = int(r["steps"]) > LIMIT
        require(restarted == (key in failed), "Unexpected solver restart")
        source[key] = x | dict(ok=ok and not restarted)
    require(
        set(source) == set(product(sm.CLOCKS, sm.BUDGETS, sm.METHODS, sm.LAWS))
        and failed <= source.keys(),
        "Incomplete estimators",
    )
    data = {}
    for t, n, m, p in product(sm.CLOCKS, sm.BUDGETS, sm.METHODS, PANELS):
        g = [source[t, n, m, law] for law in PANELS[p]]
        data[p, t, n, m, seed] = {
            k: math.sqrt(fmean(r[k] ** 2 for r in g)) for k in METRICS
        } | dict(ok=all(r["ok"] for r in g))
    floors = {}
    seen = set()
    for t, n, r in table("pairs"):
        p, m, k = r["panel"], r["method"], r["split"]
        key = p, t, n, m, k
        x = data[p, t, n, m, seed]
        floor, err, mid, diff, pred = (
            float(r[key0]) for key0 in ("floor", "rmse", "midpoint", "difference", "predicted")
        )
        require(
            key not in seen
            and min(floor, err, mid, diff, pred) >= 0
            and floor == floors.setdefault((p, k), floor)
            and math.isclose(x[k], err, abs_tol=1e-12)
            and math.isclose(math.hypot(mid, diff), err, abs_tol=1e-11),
            "Mismatched pair",
        )
        if k in ("probe", "clock"):
            x[k + "_floor"] = floor
        if k == "clock":
            x.update(difference=diff, predicted_gap=pred, midpoint=mid)
        seen.add(key)
    require(
        seen
        == set(
            product(
                sm.PAIRS,
                sm.CLOCKS,
                sm.BUDGETS,
                sm.METHODS,
                ("probe", "clock", "short", "long", "reverse"),
            )
        ),
        "Missing decomposition",
    )
    return data


def means(data, seeds):
    for p, t, n, m in product(PANELS, sm.CLOCKS, sm.BUDGETS, sm.METHODS):
        g = [data[p, t, n, m, s] for s in seeds]
        yield dict(
            panel=p,
            step=t,
            budget=n,
            model=m,
            n=len(g),
            qualified=sum(r["ok"] for r in g),
            **{k: fmean(r[k] for r in g) for k in g[0] if k != "ok"},
        )


def methods():
    yield "weighted", "active_full"
    yield from product(ACTIVE, FIXED)
    for c in ("weighted", "active_full", "active_skew", "fork_skew", "path_skew", "complete_skew"):
        yield "rotation", c
    for c in ("fork_skew", "path_skew", "complete_skew"):
        yield "active_skew", c
    for name in ("active", "fork", "path", "complete"):
        yield name + "_skew", name + "_full"
    for prior, c in product(("full", "skew"), ("fork", "path")):
        yield "complete_" + prior, c + "_" + prior


def comparisons():
    for t, n, (m, c) in product(sm.CLOCKS, NOISY, methods()):
        yield (t, n, m), (t, n, c)
    for n, m in product(NOISY, sm.METHODS):
        yield (1.0, n, m), (0.35, n, m)
    for t, m, (b, n) in product(sm.CLOCKS, sm.METHODS, combinations(NOISY, 2)):
        yield (t, n, m), (t, b, m)


def compute(data, seeds=SEEDS):
    pairs = tuple(comparisons())
    require(len(pairs) == len(set(pairs)) == 234, "Wrong contrast roster")
    tests, draws = [], []
    for p in PANELS:
        tasks = [("paired", a, b) for a, b in pairs]
        if p in sm.PAIRS:
            tasks.extend(("floor", a, a) for a in SETTINGS)
            tasks.extend(("dense", a, b) for a, b in pairs if a[2] in ACTIVE and b[2] in FIXED)
        for kind, a, b in tasks:
            tag = dict(
                kind=kind,
                panel=p,
                step=a[0],
                budget=a[1],
                model=a[2],
                base_step=b[0],
                base_budget=b[1],
                control=b[2] if kind != "floor" else "floor",
            )
            x = [data[p, *a, s] for s in seeds]
            y = [data[p, *b, s] for s in seeds]
            start = len(draws)
            for u, v, s in zip(x, y, seeds, strict=True):
                ok = u["ok"] and v["ok"]
                if kind == "paired":
                    keys = ("probe", "chain", "far") + (("difference",) if p in sm.PAIRS else ())
                    scores = {k: v[k] - u[k] for k in keys}
                    scores["margin"] = scores["probe"] - (v["repeat"] - u["repeat"])
                elif kind == "floor":
                    scores = {k: u[k + "_floor"] - u[k] for k in ("probe", "clock")}
                else:
                    left, right = data["dense", *a, s], data["dense", *b, s]
                    ok = ok and left["ok"] and right["ok"]
                    scores = dict(
                        interaction=(v["probe"] - u["probe"]) - (right["probe"] - left["probe"])
                    )
                draws.append(tag | dict(seed=s, qualified=ok, **scores))
            group = draws[start:]
            for k in scores:
                stats = statistics([r[k] for r in group], sum(r["qualified"] for r in group))
                if k not in ("interaction", "margin"):
                    base = k + "_floor" if kind == "floor" else k
                    stats.update(
                        candidate=fmean(v[k] for v in x), baseline=fmean(v[base] for v in y)
                    )
                tests.append(tag | dict(metric=k) | stats)
    require(len(tests) == 6240, "Incomplete sign tests")
    holm(tests)
    primary = {}
    for r in tests:
        metric = r["metric"]
        key = tuple(
            r[k]
            for k in ("panel", "step", "budget", "model", "base_step", "base_budget", "control")
        )
        if metric in ("margin", "interaction"):
            d = direction({"abs_" + k: v for k, v in r.items()}, "abs_")
            if metric == "margin":
                r["both"] = bool(d and d == primary[key])
            elif abs(r["benefit"]) < 0.01:
                d = 0
        else:
            d = direction(r)
            if metric == "probe" and r["kind"] == "paired":
                primary[key] = d
        r["direction"] = d
    return tests, draws


if __name__ == "__main__":
    folder = OUT / NAME
    write_csv(folder / "pilot_means.csv", list(means(read(PILOT_SEED), (PILOT_SEED,))))
    data = {}
    for s in SEEDS:
        data.update(read(s))
    write_csv(folder / "means.csv", list(means(data, SEEDS)))
    tests, draws = compute(data)
    write_csv(folder / "contrasts.csv", tests)
    write_csv(folder / "contrast_seeds.csv", draws)
    for k in (*TESTS, "difference", "clock", "interaction"):
        for kind in ("paired", "dense", "floor"):
            g = [r for r in tests if r["metric"] == k and r["kind"] == kind]
            if g:
                print(
                    kind,
                    k,
                    len(g),
                    sum(r["qualified"] == len(SEEDS) for r in g),
                    [sum(r["direction"] == d for r in g) for d in (-1, 0, 1)],
                    sum(bool(r.get("both")) for r in g),
                )
