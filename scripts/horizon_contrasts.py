"""Does the policy beat the best decision that has to be identical at both times?"""

from itertools import combinations, product
from statistics import fmean
import math

from harness.storage import require
from scripts.compare import write_csv, holm
from scripts.exposure_contrasts import rows
from scripts.horizon_scores import BLOCKS, BASE, METHODS, MODELS, TASKS, VIEWS
from scripts.orbit_contrasts import statistics
from scripts.sweep_audit import OUT

SEEDS = sum(BLOCKS.values(), ())
METRICS = (
    "ordinary",
    "longer",
    "change",
    "average",
    "either",
    "switch_miss",
    "stable_miss",
)
BOUNDS = dict(average=0.5, either=1.0)


def collect():
    pending = set(product(TASKS, SEEDS, VIEWS, METHODS))
    masses = {}
    data = {}
    for (t, m, s), r in rows(OUT / "horizon_scores.csv"):
        view = r["view"]
        key = t, s, view, m
        require(key in pending, "Unexpected forecast")
        pending.remove(key)
        v = {k: float(r[k]) for k in (*METRICS, "mass", "predicted", "wrong_order")}
        w = v["mass"]
        require(
            all(0 <= x <= 1 + 1e-12 for k, x in v.items() if k != "change")
            and 0 < w < 1
            and math.isclose(masses.setdefault((t, s, view[0]), w), w, rel_tol=1e-13)
            and math.isclose(v["ordinary"] + v["change"], v["longer"], abs_tol=1e-12)
            and math.isclose(
                v["average"] * 2, v["ordinary"] + v["longer"], abs_tol=1e-12
            )
            and math.isclose(
                v["either"],
                w * v["switch_miss"] + (1 - w) * v["stable_miss"],
                abs_tol=1e-12,
            )
            and v["average"] <= v["either"] + 1e-12 <= 2 * v["average"] + 2e-12,
            "Inconsistent horizon measures",
        )
        data[key] = v
    require(not pending, "Missing observations")
    return data


def panel():
    for m, metric in product(METHODS, BOUNDS):
        yield m, "blind", metric
    for a, b in (*combinations(BASE, 2), *((m, m + "_rate") for m in MODELS)):
        for k in METRICS:
            yield a, b, k


def contrast(data, t, v, a, b, k):
    def read(m, s):
        if m == "blind":
            return data[t, s, v, a]["mass"] * BOUNDS[k]
        return data[t, s, v, m][k]

    x, y = ([read(m, s) for s in SEEDS] for m in (a, b))
    return dict(
        task=t,
        view=v,
        model=a,
        control=b,
        metric=k,
        target=fmean(x),
        reference=fmean(y),
        **statistics([j - i for i, j in zip(x, y, strict=True)], len(SEEDS)),
    )


def direction(r):
    b = r["benefit"]
    winners = r["wins"] if b > 0 else r["n"] - r["ties"] - r["wins"]
    threshold = max(0.002, 0.10 * abs(max(r["target"], r["reference"])))
    if (
        r["p_holm"] > 0.05
        or winners <= r["n"] / 2
        or abs(b) < threshold
        or (r["low"] if b > 0 else -r["high"]) <= 0
    ):
        return 0
    return 1 if b > 0 else -1


def main():
    data = collect()
    means = []
    for t, v, m in product(TASKS, VIEWS, METHODS):
        g = [data[t, s, v, m] for s in SEEDS]
        means.append(
            dict(
                task=t,
                view=v,
                model=m,
                n=len(g),
                **{k: fmean(r[k] for r in g) for k in g[0]},
            )
        )
    family = [(t, v, *p) for t, v, p in product(TASKS, VIEWS, panel())]
    require(len(family) == len(set(family)) == 6696, "Wrong test family")
    table = [contrast(data, *args) for args in family]
    holm(table)
    for r in table:
        r["direction"] = direction(r)
    write_csv(OUT / "horizon_means.csv", means)
    write_csv(OUT / "horizon_contrasts.csv", table)
    print(len(table), sum(abs(r["direction"]) for r in table))


if __name__ == "__main__":
    main()
