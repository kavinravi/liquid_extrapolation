"""Exact two-reading linear decision limit and matched non-neural controls."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from early import GROUPS, H, SLOPE, TIMES, installed, summary
from harness import TASKS
from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT

BLOCKS = {
    "early_a": tuple(range(128258, 128274)),
    "early_b": tuple(range(128699, 128715)),
}
SEEDS = tuple(s for seeds in BLOCKS.values() for s in seeds)
EVAL = 8192
EXAMPLES = 65536
BASELINES = ("sum", "slope", "least_squares", "nearest")


def linear_minimum(readings, target):
    """Minimum empirical sign loss of any homogeneous linear contrast, including zero."""
    require(
        readings.shape == (len(target), 2)
        and target.shape == (len(readings),)
        and len(target) > 0
        and np.isfinite(readings).all()
        and np.isfinite(target).all()
        and (target != 0).all(),
        "Invalid linear oracle",
    )
    changes = Counter()
    errors = 0
    for a, b in readings.astype(float) * np.sign(target)[:, None]:
        # Sweep the score a+t*b. Exact ratios preserve opposite and repeated directions.
        if b:
            errors += int(b > 0)
            changes[-Fraction(float(a)) / Fraction(float(b))] += 1 if b < 0 else -1
        else:
            errors += 1 if a < 0 else 0.5 if a == 0 else 0
    best = min(errors, len(target) - errors)
    for cut in sorted(changes):
        errors += changes[cut]
        best = min(best, errors, len(target) - errors)
    return best / len(target)


def train(bank, neighbors=64):
    x, y = (v.numpy().astype(float) for v in bank["train"])
    for t in (TIMES["short"], TIMES["id"]):
        keep = x[:, -1, -1] == np.float32(t - H)
        a, b = x[keep, :, 0], y[keep, -1]
        require(len(a) >= neighbors, "Missing training examples")
        # Opposite assignments are equally likely. Apply the same odd symmetry to both fits.
        a, b = (np.concatenate((v, -v)) for v in (a, b))
        yield t, np.linalg.lstsq(a, b, rcond=None)[0], cKDTree(a), b, neighbors


def controls(bank):
    models = {m: {} for m in BASELINES}
    fits = {t: (v, tree, b, n) for t, v, tree, b, n in train(bank)}
    limits = {}
    for group in GROUPS:
        x, y = bank[group + "long"]
        a = x.numpy()[:, :, 0].astype(float)
        limits[group + "linear"] = linear_minimum(a, y.numpy()[:, -1, 0])
        for k, t in TIMES.items():
            grid = group + k
            if grid not in bank:
                continue
            require(
                np.array_equal(bank[grid][0].numpy()[:, :, 0], a), "Unmatched probe"
            )
            u = min(t, 2 * H)
            v, tree, b, n = fits[u]
            level = a[:, 0] + (u - H) / H * a[:, 1]
            tangent = a[:, 1] * SLOPE / H
            _, ids = tree.query(a, k=n, workers=1)
            values = dict(
                sum=np.column_stack((level, np.zeros_like(level))),
                slope=np.column_stack((level, tangent)),
                least_squares=a @ v,
                nearest=b[ids].mean(1),
            )
            for model, p in values.items():
                p[:, 0] += (t - u) * p[:, 1] / SLOPE
                # Only the last output is scored. The first is a causal estimate from one reading.
                first = np.column_stack((a[:, 0], np.zeros(len(a))))
                models[model][grid] = np.stack((first, p), 1)
    require(
        limits["linear"] == limits["half_linear"] == limits["double_linear"],
        "Changed linear limit",
    )
    return models, limits


def compute(dest, record):
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    with installed():
        for seed in SEEDS:
            start = time.perf_counter()
            bank = TASKS["early_test"].batches(seed, EVAL, EXAMPLES)
            truth = {k: y.numpy() for k, (_, y) in bank.items() if k != "train"}
            models, limits = controls(bank)
            arrays = {}
            for m, p in models.items():
                result = summary(p, truth)
                row = dict(seed=seed, model=m, **limits)
                row.update(
                    {s + "_" + k: v for s, d in result.items() for k, v in d.items()}
                )
                rows.append(row)
                arrays.update({m + "_" + s: r for s, r in p.items()})
                if m != "nearest":
                    require(
                        result["long"]["error"] >= limits["linear"],
                        "Linear bound violated",
                    )
            path = dest / f"{seed}.npz"
            if record:
                with path.open("xb") as f:
                    np.savez(f, **arrays, seconds=time.perf_counter() - start)
            else:
                with np.load(path, allow_pickle=False) as z:
                    require(
                        set(z) == set(arrays) | {"seconds"} and z["seconds"] > 0,
                        "Missing control",
                    )
                    for k, v in arrays.items():
                        np.testing.assert_array_equal(v, z[k], strict=True)
    if not record:
        write_csv(OUT / "early_controls.csv", rows)
    print(len(rows), "recorded" if record else "verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    compute(args.output, args.record)
