"""Exact lower bounds at selected scales and an independent lift-composition check."""

from fractions import Fraction as Q
from math import factorial, isqrt
from pathlib import Path

import numpy as np

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def lower(k):
    if type(k) is not int or k < 1:
        raise ValueError("Positive integer K required")
    # exp(3/2) > 4, hence 3/(64 log 4) > 1/32.
    assert sum(Q(3, 2) ** i / factorial(i) for i in range(5)) > 4
    a = Q(3, 2) ** k
    bound = (a * a - 1) / 32768
    n = isqrt(isqrt(bound.numerator // bound.denominator))
    assert n**4 <= bound < (n + 1) ** 4
    return dict(
        k=k,
        scaling=f"2^{2 * k}",
        fourth_power=str(bound),
        guarantee=n,
        increasing=float(bound) ** 0.25,
        decreasing=float(a / 16) ** 0.5,
    )


def lift(x, b):
    c, s = np.cos(np.pi * x), np.sin(np.pi * x)
    value = np.arctan2(b * s, c) / np.pi
    # Restore the integer part dropped by atan2.
    return value + 2 * np.round((x - value) / 2), b / (c * c + (b * s) ** 2)


def check():
    xs = np.arange(1001) / 1000
    z, gain = xs.copy(), np.ones_like(xs)
    errors = []
    for k in range(1, 13):
        prev = z
        z, derivative = lift(prev, 1.5)
        gain *= derivative * 4 ** (z - prev) / 4
        direct, slope = lift(xs, 1.5**k)
        reference = slope * 4 ** (direct - xs - k)
        errors.append(
            dict(
                k=k,
                phase=float(np.abs(z - direct).max()),
                derivative=float(np.abs(gain / reference - 1).max()),
            )
        )
        assert errors[-1]["derivative"] < 1e-10 and errors[-1]["phase"] < 1e-10
    return errors


def run():
    if not __debug__:
        raise RuntimeError("Proof checks require assertions")
    out = OUT / "smooth_roots"
    out.mkdir(exist_ok=True)
    write_csv(
        out / "bounds.csv",
        [lower(k) for k in (1, 4, 8, 16, 24, 32, 48, 64, 80, 120, 160, 240, 320, 480)],
    )
    write_csv(out / "checks.csv", check())
    paths = (Path(__file__), ROOT / "notes/smooth_roots.md")
    write_json(
        out / "manifest.json",
        dict(
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in paths},
            files={f: file_hash(out / f) for f in ("bounds.csv", "checks.csv")},
        ),
    )


if __name__ == "__main__":
    run()
