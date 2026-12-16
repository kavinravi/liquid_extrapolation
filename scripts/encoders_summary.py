"""Propagate all ID qualifications and compare matched architectures at both start ranges."""

from itertools import combinations, product

import encoders
from encoders.models import BASE, MODELS, PHYSICAL
from harness.storage import require
from scripts import motifs_recovery_summary as prior
from scripts.compare import write_csv
from scripts.sweep_summary import OUT

main = prior.main
SEEDS = tuple(range(58001, 58033))
METRICS = tuple(p + k for k in encoders.SPLITS[1:] for p in ("", "zero_")) + ("consistency",)
EXTRA = ("joint", "outer")


def read(parent, seeds):
    return main.read(parent, seeds, models=MODELS, metrics=METRICS, prefix="encoders_")


def comparisons():
    for (a, b), m in product(combinations(main.ORDERS, 2), MODELS):
        yield b, m, a, m
    for d in main.ORDERS:
        yield d, "liquid", d, "cfc"
        for p in ("", "lift_", "head_", "orth_"):
            for m in ("swiglu", "gru"):
                yield d, p + "liquid", d, p + m
        for m in BASE:
            for a, b in combinations(("head_", "orth_", "lift_", ""), 2):
                yield d, a + m, d, b + m
            for p in ("", "head_"):
                yield d, "orthogonal", d, p + m
        for b, a in combinations(PHYSICAL, 2):
            yield d, a, d, b


def compute(data, seeds=SEEDS):
    pairs = list(comparisons())
    require(
        len(set(pairs)) == len(pairs) == 168
        and set(data) == set(product(main.PANELS, main.ORDERS, MODELS, seeds)),
        "Missing comparison",
    )
    tests, draws = main.compare(data, seeds, pairs, extra=EXTRA)
    more, changes = prior.extra(data, seeds, MODELS)
    require(len(tests) == 3360 and len(more) == 136, "Wrong test family")
    prior.decide(tests, more)
    return tests, draws, more, changes


if __name__ == "__main__":
    for name, seeds in (("encoders_pilot", (57991,)), ("encoders_replication", SEEDS)):
        data, means = read(name, seeds)
        write_csv(OUT / name / "means.csv", means)
    for key, rows in zip(
        ("contrasts", "contrast_seeds", "thresholds", "threshold_seeds"), compute(data), strict=True
    ):
        write_csv(OUT / name / (key + ".csv"), rows)
        print(key, len(rows))
