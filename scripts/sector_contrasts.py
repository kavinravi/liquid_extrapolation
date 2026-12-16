"""Check paired transfer and the deterministic one-bit certificate."""

from itertools import combinations, product
import json

import numpy as np

from harness.storage import require
from scripts import frozen
from scripts.commission_contrasts import SEEDS
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.sector_transfer import CONTROLS, GRIDS, SOURCES, limit
from scripts.sensing_contrasts import direction
from scripts.sensing_transfer import error
from scripts.sweep_summary import OUT

PAIR = ("uncovered", "maximum", "error", "loss")
SCORES = (*PAIR, "single", "switched", "changed")


def collect(methods):
    rows = {}
    for study, seeds in frozen.BLOCKS.items():
        for r in frozen.verified(OUT, "sector", study, SOURCES):
            s, net, ctrl = int(r["case_seed"]), r["model"], r["control"]
            m = net if ctrl == "net" else ctrl
            key = m, r["grid"], s
            require(
                key not in rows
                and s in seeds
                and (
                    net in methods and int(r["seed"]) == s
                    if ctrl == "net"
                    else net == "reference" and ctrl in CONTROLS and int(r["seed"]) == 0
                ),
                "Incorrect source",
            )
            v = {k: float(r[k]) for k in SCORES}
            require(
                all(0 <= x <= 1 for x in v.values())
                and v["error"] <= v["maximum"] + 1e-12
                and v["single"] <= v["uncovered"] + 1e-12
                and v["uncovered"] <= 2 * v["single"] + 1e-12
                and (v["maximum"] < 0.25) == (v["uncovered"] == 0),
                "Invalid coverage",
            )
            rows[key] = dict(passed=int(r["passed"]), **v)
    require(
        set(rows) == set(product([*methods, *CONTROLS], GRIDS, SEEDS)), "Missing score"
    )
    for s in SEEDS:
        for arm in ("midpoint", "second"):
            require(
                rows[arm, "raw", s] == rows[arm, "shifted", s],
                "Changed geometric control",
            )
        require(
            rows["midpoint", "raw", s]["maximum"] <= error(limit(3)) + 1e-12,
            "Broken guarantee",
        )
    return rows


def summarize(data, names):
    means, checks, values = [], [], {}
    for m, g in product(names, GRIDS):
        rows = [data[m, g, s] for s in SEEDS]
        x = values[m, g] = {
            k: np.array([r[k] for r in rows]) for k in ("passed", *SCORES)
        }
        x["threshold"] = np.full(len(rows), 0.1)
        x["passive"] = np.full(len(rows), 0.25)
        means.append(
            dict(
                panel=g,
                model=m,
                passed=int(x["passed"].sum()),
                complete=int((x["uncovered"] == 0).sum()),
                **{k: x[k].mean() for k in SCORES},
            )
        )

    def compare(a, b, g, h, k, j):
        x, y = values[a, g], values[b, h]
        n = int((x["passed"] * y["passed"]).sum())
        checks.append(
            dict(
                panel=g,
                comparison_panel=h,
                model=a,
                control=b,
                metric=k,
                ref=j,
                target=x[k].mean(),
                reference=y[j].mean(),
                **statistics(y[j] - x[k], n),
            )
        )

    for g in GRIDS:
        for a, b in combinations(names, 2):
            for k in PAIR:
                compare(a, b, g, g, k, k)
        for a in names:
            for k, j in (
                ("uncovered", "threshold"),
                ("maximum", "passive"),
                ("error", "switched"),
            ):
                compare(a, a, g, g, k, j)
    for a in names:
        if a not in ("midpoint", "second"):
            for k in PAIR:
                compare(a, a, "shifted", "raw", k, k)
    require(len(checks) == 6310, "Incorrect test count")
    holm(checks)
    for r in checks:
        r["direction"] = direction(r)
    return means, checks


def main():
    cfg = json.loads((OUT.parent.parent / "configs/commission_a.json").read_text())
    methods = frozen.methods(cfg["models"])
    means, comparisons = summarize(collect(methods), [*methods, *CONTROLS])
    write_csv(OUT / "sector_means.csv", means)
    write_csv(OUT / "sector_contrasts.csv", comparisons)
    print(
        len(comparisons),
        "tests",
        sum(abs(r["direction"]) for r in comparisons),
        "decisions",
    )


if __name__ == "__main__":
    main()
