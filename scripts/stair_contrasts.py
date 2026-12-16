"""Check recording splits and compare rankings over frozen synthetic training draws."""

from itertools import combinations, product
import json

import numpy as np

from harness.storage import require
from scripts import frozen
from scripts.compare import holm, write_csv
from scripts.stair_transfer import FIXED, OMIT, PANELS, SOURCES
from scripts.sweep_summary import OUT
from scripts.tank_contrasts import SEEDS, compare, direction

PAIR = ("error", "regret", "rmse", "split", "interaction")
FIELDS = (*PAIR[:-1], "t8", "t12", "t16", "truth_tie", "pred_tie", "baseline_closer")


def collect(methods):
    data, targets = {}, {}
    for study, seeds in frozen.BLOCKS.items():
        seen = set()
        for row in frozen.verified(OUT, "stair", study, SOURCES):
            seed, model = int(row["seed"]), row["model"]
            control = row["control"]
            if seed:
                require(control == "net" and model in methods, "Unexpected model")
            else:
                require(control in FIXED, "Unexpected reference")
                model = control
            panel, omit = row["panel"], row["omit"]
            key = model, seed, panel, omit
            x = {k: float(row[k]) for k in FIELDS}
            x["interaction"] = x["error"] - x["split"]
            x["passed"] = int(row["passed"])
            n = int(row["pairs"])
            target = (n, x["truth_tie"], x["baseline_closer"])
            require(
                key not in seen
                and 0 < n <= 80
                and targets.setdefault((panel, omit), target) == target
                and all(np.isfinite(x[k]) and 0 <= x[k] for k in FIELDS)
                and all(x[k] <= 1 for k in FIELDS if k not in ("regret", "rmse"))
                and abs(x["error"] - (x["t8"] + x["t12"] + x["t16"]) / 3) < 1e-12
                and (model != "blind" or x["error"] == x["split"] == 0.5)
                and data.setdefault(key, x) == x,
                "Invalid measured ranking",
            )
            seen.add(key)
        require(
            seen
            == set(product(methods, seeds, PANELS, OMIT))
            | set(product(FIXED, [0], PANELS, OMIT)),
            "Incomplete comparison",
        )
    for omit in OMIT:
        size = tuple(targets[p, omit][0] for p in PANELS)
        require(
            size[0] == size[1] + size[2]
            and size[0]
            == (80 if omit == "none" else 72 if omit.startswith("valve") else 70),
            "Unmatched fold",
        )
    require(
        tuple(targets[p, "none"][0] for p in PANELS) == (80, 30, 50), "Unexpected panel"
    )
    return data


def cases(methods):
    for a, b in combinations([*methods, *FIXED], 2):
        if a in FIXED and b in FIXED:
            continue
        for k in PAIR:
            yield a, b, k, k
    for model in methods:
        yield model, model, "error", "split"


def main():
    cfg = json.loads(
        (OUT.parent.parent / "configs/commission_dev_low.json").read_text()
    )
    methods = frozen.methods(cfg["models"])
    tests = list(cases(methods))
    require(len(tests) == len(set(tests)) == 4432, "Changed comparisons")
    data = collect(methods)
    means, results = [], []
    for panel in PANELS:
        values = {}
        for m in (*methods, *FIXED):
            rows = [
                [data[m, 0 if m in FIXED else s, panel, o] for s in SEEDS] for o in OMIT
            ]
            values[m] = {
                k: np.array([[r[k] for r in row] for row in rows]) for k in rows[0][0]
            }
            n = 1 if m in FIXED else len(SEEDS)
            means.append(
                dict(
                    panel=panel,
                    model=m,
                    n=n,
                    passed=int(values[m]["passed"][0, :n].sum()),
                    **{
                        k: v[0, :n].mean()
                        for k, v in values[m].items()
                        if k != "passed"
                    },
                )
            )
        results.extend(dict(panel=panel, **compare(values, *c)) for c in tests)
    require(len(results) == 13296, "Missing tests")
    holm(results)
    for r in results:
        r["direction"] = direction(r)
    write_csv(OUT / "stair_means.csv", means)
    write_csv(OUT / "stair_contrasts.csv", results)
    print(
        len(results),
        "comparisons",
        sum(abs(r["direction"]) for r in results),
        "decisions",
    )


if __name__ == "__main__":
    main()
