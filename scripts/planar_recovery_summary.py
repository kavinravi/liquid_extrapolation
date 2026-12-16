"""Compare estimation and training with identical measurements on the same systems."""

import csv
import json
import math
from itertools import product

from harness.storage import require
from scripts.compare import write_csv
from scripts.planar_contrasts import (
    METRICS,
    MODELS,
    PANELS,
    PARENT,
    SEEDS,
    SPLITS,
    TASKS,
    load,
    panels,
)
from scripts.planar_recovery import COPIED, METHODS, NOISE
from scripts.planar_recovery_replication import NAME
from scripts.readout_contrasts import compare
from scripts.sweep_summary import OUT
from study.run import file_hash

PREFIX = {0.0: "clean_", 0.1: "noisy_"}
ALL = MODELS + tuple(PREFIX[n] + m for n, m in product(NOISE, METHODS))


def pairs():
    for prefix in PREFIX.values():
        for m in ("map", "shared", "field4", "copy_refined", "discover_3"):
            yield prefix + "wide", prefix + m
        for m in (
            "copy_field",
            "copy_euler",
            "copy_frozen",
            "field",
            "field4",
            "first",
            "discover_3",
        ):
            yield prefix + "copy_refined", prefix + m
        for m in ("field", "first"):
            yield prefix + "field4", prefix + m
    for m in COPIED:
        yield "clean_copy_" + m, m
    for m, c in product(
        ("wide", "copy_refined"), ("gru", "liquid", "context_liquid", "context_gru")
    ):
        yield "clean_" + m, c


def read(folder, identity, seed, data):
    meta = json.loads((folder / "manifest.json").read_text())
    p = folder / "scores.csv"
    require(
        meta["study"] == identity
        and meta["seed"] == seed
        and meta["files"][p.name] == file_hash(p),
        "Wrong archive",
    )
    with p.open() as f:
        for r, (task, n, m) in zip(csv.DictReader(f), product(TASKS, NOISE, METHODS), strict=True):
            t = "planar_" + task
            zero = data[task, "swiglu", seed]
            ok = float(r["id"]) < 0.5 * zero["zero_id"]
            require(
                (
                    r["task"],
                    int(r["seed"]),
                    float(r["noise"]),
                    r["method"],
                    r["train_key"],
                    r["id_ok"],
                )
                == (t, seed, n, m, meta["keys"][t]["train"], str(ok)),
                "Mismatched observations",
            )
            row = {k: zero[k] if k.startswith("zero_") else float(r[k]) for k in METRICS}
            require(
                all(0 <= v < math.inf for v in row.values())
                and all(
                    0 <= float(r[k]) < math.inf
                    for k in ("train", *(s + "_lift" for s in SPLITS[1:]))
                ),
                "Invalid score",
            )
            data[task, PREFIX[n] + m, seed] = row | dict(id_ok=ok, first=True)


def study(parent, name, seeds):
    data = load(OUT / parent, seeds)
    identity = json.loads((OUT / parent / "plan.json").read_text())["identity"]
    for s in seeds:
        folder = OUT / name / str(s) if len(seeds) > 1 else OUT / name
        read(folder, identity, s, data)
    return panels(data, ALL, seeds)


if __name__ == "__main__":
    for parent, name, seeds in (
        ("planar_pilot", "planar_recovery", (54991,)),
        (PARENT, NAME, SEEDS),
    ):
        grid, means = study(parent, name, seeds)
        write_csv(OUT / name / "means.csv", means)
    tests, draws = compare(grid, SEEDS, PANELS, ALL, tuple(pairs()))
    require(len(tests) == 440, "Wrong family")
    write_csv(OUT / NAME / "contrasts.csv", tests)
    write_csv(OUT / NAME / "contrast_seeds.csv", draws)
    print(
        len(draws),
        sum(r["qualified"] == len(SEEDS) for r in tests),
        [sum(r["direction"] == v for r in tests) for v in (-1, 0, 1)],
        sum(r["both"] for r in tests),
    )
