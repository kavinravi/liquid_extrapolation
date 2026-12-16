"""Read verified speed estimates and compare forecasts after integrating the unknown phase."""

import csv
import json
import math
from itertools import product
from statistics import fmean

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.speed_replication import NAME, SEEDS
from scripts.speed_study import DURATIONS, ORDERS, HEADS
from scripts.sweep_summary import OUT
from study.run import file_hash

BASE = OUT / NAME
GRID = tuple(product(DURATIONS, repeat=2))
PANELS = (*GRID, ("all", "all"))
COUNTS = tuple(2 * n for n in ORDERS)
METHODS = ((0, "spectral"), (0, "zero"), *product(COUNTS, HEADS))
METRICS = ("floor", "risk", "excess", "observed", "decode_s", "bank_s")


def read(seed):
    folder = BASE / str(seed)
    meta = json.loads((folder / "manifest.json").read_text())
    for k in ("fit.csv", "scores.csv"):
        require(meta["seed"] == seed and meta["files"][k] == file_hash(folder / k), "Changed score")
    with (folder / "fit.csv").open() as f:
        (fit,) = csv.DictReader(f)
    good = float(fit["id_a"]) >= 0 and float(fit["id_b"]) >= 0
    require(good and int(fit["seed"]) == seed and fit["id_ok"] in ("True", "False"), "Invalid fit")
    data, floors = {}, {}
    with (folder / "scores.csv").open() as f:
        for r in csv.DictReader(f):
            a, b, n = (int(r[k]) for k in ("a", "b", "states"))
            key = (a, b, n, r["method"])
            d = {k: float(r[k] or 0) for k in METRICS}
            require(
                key not in data
                and int(r["seed"]) == seed
                and r["id_ok"] == fit["id_ok"]
                and all(0 <= v < math.inf for v in d.values())
                and math.isclose(d["risk"], d["floor"] + d["excess"], rel_tol=1e-14, abs_tol=1e-15)
                and d["floor"] == floors.setdefault((a, b), d["floor"])
                and (key[-1] != "zero" or abs(d["risk"] - 0.5) < 1e-14)
                and (n == 0 or 0 <= float(r["quadrature"]) < 1.0e-8),
                "Invalid forecast or numerical check",
            )
            data[key] = d
    require(set(data) == {(*p, *m) for p, m in product(GRID, METHODS)}, "Missing comparison")
    for n, m in METHODS:
        data["all", "all", n, m] = {k: fmean(data[a, b, n, m][k] for a, b in GRID) for k in METRICS}
    return data, fit


def decide(r):
    if (
        r["p_holm"] > 0.05
        or r["n"] != r["qualified"]
        or abs(r["benefit"]) < max(0.005, 0.05 * max(r["lift"], r["baseline"]))
    ):
        return 0
    if r["wins"] > r["n"] / 2 and r["low"] > 0:
        return 1
    if r["n"] - r["wins"] - r["ties"] > r["n"] / 2 and r["high"] < 0:
        return -1
    return 0


def summarize(seeds=SEEDS):
    data, fits = zip(*(read(seed) for seed in seeds), strict=True)
    qualified = sum(r["id_ok"] == "True" for r in fits)
    means, tests, draws = [], [], []
    for a, b in PANELS:
        for n, m in METHODS:
            means.append(
                dict(
                    a=a,
                    b=b,
                    states=n,
                    method=m,
                    n=len(data),
                    qualified=qualified,
                    **{k: fmean(d[a, b, n, m][k] for d in data) for k in METRICS},
                )
            )
        for n, c in product(COUNTS, ("fixed", "weighted", "zero")):
            tag = dict(a=a, b=b, states=n, control=c)
            group = []
            for seed, d in zip(seeds, data, strict=True):
                p = d[a, b, n, "lift"]["risk"]
                q = d[a, b, 0 if c == "zero" else n, c]["risk"]
                group.append(tag | dict(seed=seed, lift=p, baseline=q, benefit=q - p))
            draws.extend(group)
            stat = statistics([r["benefit"] for r in group], qualified)
            tests.append(
                tag
                | dict(
                    lift=fmean(r["lift"] for r in group),
                    baseline=fmean(r["baseline"] for r in group),
                )
                | stat
            )
    holm(tests)
    for r in tests:
        r["direction"] = decide(r)
    require(
        len(tests) == 306 and len(draws) == 306 * len(data) and len(means) == 340,
        "Incomplete family",
    )
    return means, tests, draws, list(fits)


if __name__ == "__main__":
    means, tests, draws, fits = summarize()
    for k, rows in (
        ("means", means),
        ("contrasts", tests),
        ("contrast_seeds", draws),
        ("fits", fits),
    ):
        write_csv(BASE / f"{k}.csv", rows)
    print(
        len(draws),
        tests[0]["qualified"],
        [sum(r["direction"] == j for r in tests) for j in (-1, 0, 1)],
    )
