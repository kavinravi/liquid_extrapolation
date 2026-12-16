"""Best affine sign rule for two observed readings, including a free intercept."""

import argparse
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import product

import numpy as np

from early import GROUPS, installed
from harness import TASKS
from harness.storage import require
from scripts import early_contrasts as base
from scripts.compare import holm, write_csv
from scripts.early_controls import EVAL, SEEDS, linear_minimum
from scripts.sweep_summary import OUT

PATH = OUT / "early_lines.csv"


def integers(x):
    """Exact common denominator. Bound the differences before dividing as doubles."""
    scale = max(float(v).as_integer_ratio()[1] for v in x.flat)
    require(
        scale <= 2**1023 and float(np.max(np.abs(x))) * scale <= 2**52,
        "Measurement precision outside exact grid",
    )
    return (x.astype(np.float64) * float(scale)).astype(np.int64), scale


def cuts(dx, dy):
    """Order rational crossings and mark the last occurrence of each distinct value."""
    ratio = np.divide(-dx, dy, dtype=np.float64)
    order = ratio.argsort()
    v = ratio[order]
    ends = np.ones(len(v), bool)
    equal = np.flatnonzero(v[1:] == v[:-1])
    if equal.size:
        for group in np.split(equal, np.flatnonzero(np.diff(equal) > 1) + 1):
            left, right = group[0], group[-1] + 2
            pairs = sorted(
                (Fraction(-int(dx[i]), int(dy[i])), i) for i in order[left:right]
            )
            order[left:right] = [i for _, i in pairs]
            ends[left : right - 1] = [a[0] != b[0] for a, b in zip(pairs, pairs[1:])]
    return order, ends


def witness(x, y, coef):
    """Use exact integers without dot-product roundoff to verify a strict line."""
    points, scale = integers(x)
    a, b, c = map(int, coef)
    scores = [a * int(u) + b * int(v) + c * scale for u, v in points]
    require(all(scores), "Ambiguous line witness")
    return sum((t > 0) != (label > 0) for t, label in zip(scores, y, strict=True))


def optimum(x, y):
    require(
        x.ndim == 2
        and x.shape[1] == 2
        and y.shape == (len(x),)
        and len(x) > 0
        and x.dtype in (np.float32, np.float64)
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and np.all(y != 0),
        "Invalid two-reading labels",
    )
    points, scale = integers(x)
    unique, inverse = np.unique(points, axis=0, return_inverse=True)
    weights = np.zeros(len(unique), dtype=np.int64)
    np.add.at(weights, inverse.ravel(), np.sign(y).astype(np.int64))
    keep = weights != 0
    unique, w = unique[keep], weights[keep]
    total = int(w.sum())
    best = max(total, 0)
    line = (0, 0, 1 if total >= 0 else -1)
    for (u, v), pivot in zip(unique, w, strict=True):
        dx, dy = (unique - [u, v]).T
        initial = w[(dy < 0) | ((dy == 0) & (dx > 0))].sum()
        mask = dy != 0
        dx, dy = dx[mask], dy[mask]
        order, ends = cuts(dx, dy)
        changes = (np.sign(dy) * w[mask])[order]
        valid = np.flatnonzero(ends)
        masses = np.concatenate(([initial], initial + changes.cumsum()[valid]))
        lo, hi = masses.argmin(), masses.argmax()
        for sign, index, score in (
            (1, hi, masses[hi]),
            (-1, lo, total - pivot - masses[lo]),
        ):
            gain = int(score + max(0, pivot))
            if gain <= best:
                continue
            best = gain

            def edge(j):
                i = order[valid[j]]
                return Fraction(-int(dx[i]), int(dy[i]))

            if len(valid) == 0:
                t = Fraction(0)
            elif index == 0:
                t = edge(0) - 1
            elif index == len(valid):
                t = edge(index - 1) + 1
            else:
                t = (edge(index - 1) + edge(index)) / 2
            a, b = 2 * sign * t.denominator, 2 * sign * t.numerator
            c = (1 if pivot > 0 else -1) - a * int(u) - b * int(v)
            line = (a * scale, b * scale, c)
    errors = int((y > 0).sum()) - best
    require(witness(x, y, line) == errors, "Wrong optimum witness")
    return errors, line


def pairs(seed):
    with installed():
        bank = TASKS["early_test"].batches(seed, EVAL)
    for g in GROUPS:
        obs, tgt = bank[g + "long"]
        x, y = obs[:, :, 0].contiguous().numpy(), tgt[:, -1, 0].contiguous().numpy()
        if not g:
            original = x, y
        if g in ("double_", "half_"):
            factor = 2 if g == "double_" else 0.5
            for a, b in zip(original, (x, y), strict=True):
                np.testing.assert_array_equal(a * factor, b)
        else:
            yield g, x, y


def generate():
    for s in SEEDS:
        for g, x, y in pairs(s):
            errors, (a, b, c) = optimum(x, y)
            base_error = linear_minimum(x, y)
            require(
                0.125 <= errors / len(y) <= base_error <= 0.5,
                "Decision limits inconsistent",
            )
            yield dict(
                seed=s,
                grid=g + "long",
                n=len(x),
                linear=base_error,
                errors=errors,
                a=a,
                b=b,
                c=c,
                digest=sha256(x.tobytes() + y.tobytes()).hexdigest(),
            )
        print(s, "two grids checked", flush=True)


def comparisons():
    cfg = base.selection()
    data = base.collect(cfg)
    with PATH.open() as f:
        lines = list(csv.DictReader(f))
    require(len(lines) == len(SEEDS) * 2, "Missing affine decision results")
    by = {(int(r["seed"]), r["grid"]): r for r in lines}
    for i, s in enumerate(SEEDS):
        for g, x, y in pairs(s):
            r = by[s, g + "long"]
            errors = int(r["errors"])
            require(
                int(r["n"]) == len(y)
                and sha256(x.tobytes() + y.tobytes()).hexdigest() == r["digest"]
                and witness(x, y, tuple(r[k] for k in "abc")) == errors,
                "Invalid supporting line",
            )
            for records in data.values():
                for key in (g,) if g else ("", "half_", "double_"):
                    require(
                        records[i][key + "linear"] == float(r["linear"]),
                        "Wrong reading set",
                    )
                    records[i][key + "affine"] = errors / len(y)
    tests = []
    for m, g in product(data, GROUPS):
        for method in ("project_", "") if m in cfg["models"] else ("project_",):
            tests.append(
                base.contrast(data, m, m, g + method + "long_error", g + "affine")
            )
    require(len(tests) == 144, "Wrong family size")
    holm(tests)
    for r in tests:
        r["direction"] = base.direction(r | {"reference_metric": "linear"})
    write_csv(OUT / "early_affine_contrasts.csv", tests)
    print(len(tests), "tests", sum(abs(r["direction"]) for r in tests), "decisions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--compute", action="store_true", help="Rebuild the exact lines before analysis"
    )
    if p.parse_args().compute:
        write_csv(PATH, list(generate()))
    else:
        comparisons()
