"""Paired active design tests. A numerical failure affects only the corresponding comparisons."""

from itertools import product
import json
import math
from statistics import fmean

from harness.storage import require
from scripts import curves_active as a
from scripts.compare import holm, write_csv
from scripts.mixing_active_summary import tables
from scripts.orbit_contrasts import statistics
from scripts.impact_summary import decision

GEOMETRY = ("field", "tangent", "grid")
FORECAST = ("id", "eight", "mixed", "m24", "m32", "m48")
METRICS = (*GEOMETRY, *FORECAST, "response_id", "response_mixed", "margin")
BY_TIME = dict(zip(a.LENGTHS, FORECAST, strict=True))
TOL = 1e-5


def tag(key):
    budget, n, cap, policy = key
    return f"{budget}_{n}_{policy}_{cap}"


def pairs():
    roster = set(a.designs())
    for item in a.designs():
        budget, n, cap, method = item
        if method == "single":
            yield item, (budget, n, 0, "base")
        if method == "stretch":
            yield item, (budget, n, cap, "repeat")
            if cap == 4:
                yield item, (budget, n, 0, "base")
                yield item, (budget, n, 4, "single")
        if cap >= 4 and method in ("stretch", "repeat"):
            yield item, (budget, n, cap // 2, method)
            for alt in ((budget, n // 2, cap, method), (budget // 4, n, cap, method)):
                if alt in roster:
                    yield item, alt


def collect(name, seeds, designs=a.designs):
    roster = set(designs())
    rows = {}
    labels = {}
    for seed in seeds:
        folder = a.OUT / name / str(seed)
        meta = json.loads((folder / "manifest.json").read_text())
        require(meta["seed"] == seed and meta["cases"] == a.CASES, "Invalid system")
        for file in ("estimates", "scores"):
            for r in tables(folder, meta, file):
                budget, n, cap, policy = spec = (
                    int(r["budget"]),
                    int(r["nodes"]),
                    int(r["cap"]),
                    r["policy"],
                )
                law = r["law"]
                key = law, spec, seed
                require(
                    law in a.c.LAWS and spec in roster and int(r["seed"]) == seed, "Unexpected fit"
                )
                if file == "estimates":
                    fields = {
                        k: float(r[k])
                        for k in (*GEOMETRY, "worst", "truth_gap", "fit_s", "test_s", "wrong")
                    }
                    share = 2 * (3 * (budget - 320) // (8 * max(cap, 1)))
                    tokens = (
                        budget
                        if policy in ("base", "single")
                        else budget + share * cap * (cap - 1) // 2
                    )
                    require(
                        key not in rows
                        and int(r["tokens"]) == tokens
                        and fields["wrong"] in (0, 2, 4)
                        and all(0 <= v < math.inf for v in fields.values()),
                        "Invalid estimate",
                    )
                    rows[key] = fields | dict(tokens=tokens)
                else:
                    metric = BY_TIME[int(r["t"])]
                    x = rows[key]
                    rmse, response, gap, zero = (
                        float(r[k]) for k in ("rmse", "response", "max_gap", "zero")
                    )
                    require(
                        metric not in x
                        and 0 <= rmse < math.inf
                        and -math.inf < response <= 1
                        and 0 <= gap < math.inf
                        and 0 < zero < math.inf
                        and labels.setdefault((law, seed, metric), zero) == zero,
                        "Invalid score",
                    )
                    x[metric] = rmse
                    x["gap_" + metric] = gap
                    x["response_" + metric] = response
                    if metric == "id":
                        x["eligible"] = int(
                            rmse < 0.5 * zero
                            and response >= 0.1
                            and max(gap, x["truth_gap"]) <= TOL
                        )
    means = []
    require(len(rows) == len(seeds) * len(roster) * len(a.c.LAWS), "Incomplete fits")
    for law, spec in product(a.c.LAWS, designs()):
        group = [rows[law, spec, s] for s in seeds]
        for row in group:
            require(all(q in row for q in FORECAST), "Missing forecast")
            row["margin"] = row["mixed"] - row["id"]
        out = dict(law=law, model=tag(spec), n=len(seeds))
        for k in group[0]:
            values = [r[k] for r in group]
            if k == "eligible":
                out[k] = sum(values)
            elif k == "wrong":
                out[k] = sum(v > 0 for v in values)
            elif k.startswith("gap_") or k == "truth_gap":
                out[k] = max(values)
                out["failed_" + k] = sum(v > TOL for v in values)
            else:
                out[k] = fmean(values)
        means.append(out)
    write_csv(a.OUT / name / "means.csv", means)
    return rows


def qualifies(row, metric):
    if metric in GEOMETRY:
        return True
    k = metric.removeprefix("response_")
    if k == "margin":
        k = "mixed"
    return max(row["gap_" + k], row["truth_gap"]) <= TOL and (k == "id" or bool(row["eligible"]))


def compare(data, seeds, comparisons=pairs, count=134):
    roster = list(comparisons())
    require(len(roster) == len(set(map(frozenset, roster))) == count, "Changed comparisons")
    tests, draws = [], []
    for law, (left, right) in product(a.c.LAWS, roster):
        code = dict(law=law, model=tag(left), control=tag(right))
        group = []
        for s in seeds:
            x, y = data[law, left, s], data[law, right, s]
            delta = {k: x[k] - y[k] if k.startswith("response_") else y[k] - x[k] for k in METRICS}
            passed = {"ok_" + k: int(qualifies(x, k) and qualifies(y, k)) for k in METRICS}
            group.append(code | dict(seed=s) | delta | passed)
        draws.extend(group)
        for metric in METRICS:
            xs = [r[metric] for r in group]
            n = sum(r["ok_" + metric] for r in group)
            x, y = (fmean(data[law, key, s][metric] for s in seeds) for key in (left, right))
            tests.append(code | dict(metric=metric, candidate=x, baseline=y) | statistics(xs, n))
    require(len(tests) == 36 * count, "Changed correction family")
    holm(tests)
    for r in tests:
        if r["metric"] in GEOMETRY:
            g = r["benefit"]
            ok = (
                abs(g) >= max(1e-6, 0.1 * max(r["candidate"], r["baseline"]))
                and r["p_holm"] <= 0.05
            )
            r["direction"] = (
                (
                    1
                    if g > 0 and r["low"] > 0 and r["wins"] > r["n"] / 2
                    else -1
                    if g < 0 and r["high"] < 0 and r["n"] - r["wins"] - r["ties"] > r["n"] / 2
                    else 0
                )
                if ok
                else 0
            )
        else:
            r["direction"] = decision(r)
        if r["metric"] == "mixed":
            primary = r["direction"]
        if r["metric"] == "margin":
            r["beyond_id"] = bool(primary and r["direction"] == primary)
    return tests, draws


if __name__ == "__main__":
    collect(a.NAME, (a.PILOT,))
    data = collect(a.FULL, a.SEEDS)
    for name, rows in zip(("contrasts", "contrast_seeds"), compare(data, a.SEEDS), strict=True):
        write_csv(a.OUT / a.FULL / (name + ".csv"), rows)
        print(name, len(rows))
