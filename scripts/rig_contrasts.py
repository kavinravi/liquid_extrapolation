"""Paired multichannel transfer on held schedules, with time-block deletion checks."""

import json
from itertools import combinations, product

import numpy as np

from harness.storage import require
from scripts import frozen
from scripts.compare import holm, write_csv
from scripts.rig_transfer import CONDITIONS, FIXED, NAMES, OMIT, SOURCES
from scripts.sweep_summary import OUT
from scripts.tank_contrasts import SEEDS, compare, direction

PANELS = {k: (k,) for k in NAMES} | {"pressure": NAMES[1:]}
PAIR = ("hold", "dense", "split", "mean", "terminal", "worst", "interaction")
OWN = ("floor", "dense", "mean", "split", "switched", "previous", "swap")
SCORES = (
    *CONDITIONS,
    "floor",
    "swap",
    "joint",
    "movement",
    "terminal",
    "worst",
    "s1",
    "s2",
)


def collect(methods):
    data, floors = {}, {}
    for study, seeds in frozen.BLOCKS.items():
        seen = set()
        for row in frozen.verified(OUT, "rig", study, SOURCES):
            name, omit = row["record"], row["omit"]
            seed = int(row["seed"])
            control = row["control"]
            model = row["model"] if seed else control
            require(
                (control == "net" and model in methods if seed else model in FIXED),
                "Unknown prediction",
            )
            key = model, seed, name, omit
            sensors = ("s3", "s4") if name == "thermal" else ()
            a = {k: float(row[k]) for k in (*SCORES, *sensors)}
            require(
                key not in seen
                and all(np.isfinite(v) and v >= 0 for v in a.values())
                and floors.setdefault((name, omit), a["floor"]) == a["floor"]
                and a["worst"] == max(a[k] for k in ("s1", "s2", *sensors))
                and (model != "persist" or abs(a["hold"] - 1) < 1e-12),
                "Bad score",
            )
            a["passed"] = int(row["passed"])
            a["interaction"] = a["hold"] - a["dense"]
            require(data.setdefault(key, a) == a, "Different references")
            seen.add(key)
        require(
            seen
            == set(product(methods, seeds, NAMES, OMIT))
            | set(product(FIXED, [0], NAMES, OMIT)),
            "Incomplete transfer",
        )
    return data


def grouped(data, model, records):
    panels = []
    for name in records:
        block = [
            [data[model, s if model not in FIXED else 0, name, q] for s in SEEDS]
            for q in OMIT
        ]
        panels.append(
            {k: np.array([[a[k] for a in row] for row in block]) for k in block[0][0]}
        )
    result = {}
    for k in panels[0]:
        a = np.stack([p[k] for p in panels])
        if k == "passed":
            require(np.all(a == a[0, 0]), "Gate varies across records")
        values = a.mean(0)
        if len(panels) > 1:
            leftover = [np.delete(a[:, 0], i, 0).mean(0) for i in range(len(panels))]
            values = np.vstack([values, *leftover])
        result[k] = values
    return result


def cases(methods):
    for a, b in combinations([*methods, *FIXED], 2):
        if a in FIXED and b in FIXED:
            continue
        for k in PAIR:
            yield a, b, k, k
    for a, k in product(methods, OWN):
        yield a, a, "hold", k


def main():
    methods = frozen.methods(
        json.loads((OUT.parent.parent / "configs/commission_dev_low.json").read_text())[
            "models"
        ]
    )
    keys = list(cases(methods))
    require(len(keys) == len(set(keys)) == 5264, "Changed comparisons")
    data = collect(methods)
    means, results = [], []
    for panel, names in PANELS.items():
        values = {k: grouped(data, k, names) for k in (*methods, *FIXED)}
        for k, v in values.items():
            n = 1 if k in FIXED else len(SEEDS)
            means.append(
                dict(
                    panel=panel,
                    model=k,
                    n=n,
                    passed=int(v["passed"][0, :n].sum()),
                    **{
                        field: z[0, :n].mean()
                        for field, z in v.items()
                        if field != "passed"
                    },
                )
            )
        results.extend(dict(panel=panel, **compare(values, *key)) for key in keys)
    require(len(results) == 26320, "Missing panel")
    holm(results)
    for r in results:
        r["direction"] = direction(r)
    write_csv(OUT / "rig_means.csv", means)
    write_csv(OUT / "rig_contrasts.csv", results)
    print(
        len(results),
        "comparisons",
        sum(abs(r["direction"]) for r in results),
        "decisions",
    )


if __name__ == "__main__":
    main()
