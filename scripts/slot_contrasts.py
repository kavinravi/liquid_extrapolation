"""Compare physical and virtual sampling slots across the archived policy tables."""

import csv
import json
import lzma
from itertools import combinations, product

import numpy as np

from harness.storage import require
from scripts import frozen, spin_contrasts as spin
from scripts.commission_contrasts import SEEDS
from scripts.compare import holm, write_csv
from scripts.orbit_contrasts import statistics
from scripts.sector_transfer import CONTROLS, GRIDS, R, arc
from scripts.sensing_contrasts import direction
from scripts.sensing_transfer import BLIND_LOSS
from scripts.slot_export import METHODS
from scripts.sweep_summary import OUT

TESTS = ("fixed25_two_loss", "varying25_two_loss")


def deterministic(lines, centers):
    z = (lines[0, ..., 0] + 1j * lines[0, ..., 1]) * centers.conj()
    return (1 - R * spin.minimum(z, arc(0.25) / 2 + spin.HALF).min()) / 2


def read(methods):
    original = spin.load(methods)
    rows = {}
    bank = {s: {b: spin.center(s, b / 100) for b in spin.BANDS} for s in SEEDS}
    with lzma.open(OUT / "slot_choices.csv.xz", "rt", newline="") as f:
        data = csv.reader(f)
        require(
            next(data) == [*spin.HEADER[:3], "variant", *spin.HEADER[3:]],
            "Unknown table schema",
        )
        for seed, model, g, v, *fields in data:
            s = int(seed)
            key = model, g, s
            require(
                key in original and v in METHODS and (*key, v) not in rows,
                "Invalid policy",
            )
            lines = spin.decode(fields)
            results = spin.risks(lines, bank[s])
            if model in ("midpoint", "second") and v != "wrong":
                require(
                    all(x == original[key][k] for k, x in results.items()),
                    "Changed geometric prediction",
                )
            rows[*key, v] = dict(
                seed=s,
                model=model,
                panel=g,
                variant=v,
                passed=original[key]["passed"],
                deterministic=deterministic(lines, bank[s][25]),
                **results,
            )
    require(
        len(rows) == len(original) * len(METHODS) == 12480, "Missing virtual decisions"
    )
    return original, rows


def summarize(original, rows, names):
    means, tests, groups = [], [], {}
    for m, g, v in product(names, GRIDS, (*METHODS, "original")):
        r = [original[m, g, s] if v == "original" else rows[m, g, s, v] for s in SEEDS]
        groups[m, g, v] = x = {
            k: np.array([row[k] for row in r]) for k in ("passed", *spin.TESTS)
        }
        if v == "original":
            continue
        x["deterministic"] = np.array([row["deterministic"] for row in r])
        mean = dict(model=m, panel=g, variant=v, passed=x["passed"].sum())
        for k in (*spin.TESTS, "deterministic"):
            mean[k] = x[k].mean()
            mean[k + "_peak"] = x[k].max()
            mean[k + "_count"] = (spin.passive_ok(x[k]) * x["passed"]).sum()
        means.append(mean)

    def compare(g, k, a, u, b, v):
        x = groups[a, g, u]
        y = x if v == "passive" else groups[b, g, v]
        n = int((x["passed"] * y["passed"]).sum())
        ref = np.full_like(x[k], BLIND_LOSS) if v == "passive" else y[k]
        tests.append(
            dict(
                panel=g,
                metric=k,
                model=a,
                variant=u,
                control=b,
                comparison_variant=v,
                target=x[k].mean(),
                reference=ref.mean(),
                **statistics(ref - x[k], n),
            )
        )

    for g, k in product(GRIDS, TESTS):
        for v in METHODS:
            for a in names:
                for other in ("original", "passive"):
                    compare(g, k, a, v, a, other)
                if v != "first":
                    compare(g, k, a, "first", a, v)
            for a, b in combinations(names, 2):
                compare(g, k, a, v, b, v)
    require(len(tests) == 17004, "Incomplete slot comparisons")
    holm(tests)
    for r in tests:
        r["direction"] = direction(r)
    return means, tests


def main():
    cfg = json.loads((OUT.parent.parent / "configs/commission_a.json").read_text())
    methods = frozen.methods(cfg["models"])
    original, rows = read(methods)
    means, tests = summarize(original, rows, [*methods, *CONTROLS])
    write_csv(OUT / "slot_fits.csv", list(rows.values()))
    write_csv(OUT / "slot_means.csv", means)
    write_csv(OUT / "slot_contrasts.csv", tests)
    print(len(tests), "tests", sum(abs(r["direction"]) for r in tests), "decisions")
    print(
        "Maximum slack", max(r[f"slack{b}"] for r in rows.values() for b in spin.BANDS)
    )


if __name__ == "__main__":
    main()
