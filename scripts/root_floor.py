"""Rational certificate for the best uniform approximation by two stable scalar steps."""

from bisect import bisect_right
from fractions import Fraction as Q
from itertools import pairwise
from pathlib import Path

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

KNOTS = tuple(map(Q, [0, "43/18", "17/6", "13/3", 5, 8, 9, 15, 16]))
VALUES = tuple(map(Q, [0, "43/36", "59/36", *KNOTS[1:-2]]))
BEST = Q(1, 12)


def interp(x, knots, values):
    if not knots[0] <= x <= knots[-1] or len(values) != len(knots):
        raise ValueError("Expected a scalar self-map on the interval")
    j = min(len(knots) - 2, bisect_right(knots, x) - 1)
    return values[j] + (x - knots[j]) * (values[j + 1] - values[j]) / (knots[j + 1] - knots[j])


def root(x):
    return interp(x, KNOTS, VALUES)


def full(x):
    adjustment = interp(x, (0, *KNOTS[3:]), (0, -BEST, BEST, BEST, -BEST, -BEST, BEST))
    return root(root(x)) + adjustment


def certificate():
    table = []
    # No unlisted preimage of a knot can create an extra corner in the composition.
    for x, y in pairwise(KNOTS):
        assert not any(root(x) < z < root(y) for z in KNOTS)
        assert 0 <= root(y) - root(x) <= y - x
        slope = (full(y) - full(x)) / (y - x)
        assert Q(3, 13) <= slope <= Q(11, 12)
        if 5 <= x and y <= 15:
            assert slope <= Q(5, 18)
    for x in KNOTS:
        y, x2 = root(x), full(x)
        assert 0 <= y <= 16 and 0 <= x2 <= x / 2 and abs(x2 - root(y)) <= BEST
        table.append(
            dict(
                x=str(x),
                candidate=str(y),
                composed=str(root(y)),
                target=str(x2),
                residual=str(x2 - root(y)),
            )
        )
    assert max(abs(full(x) - root(root(x))) for x in KNOTS) == BEST
    assert full(15) == Q(13, 3) - BEST and full(16) == 5 + BEST
    # Required interval of intermediate values for *any* map within BEST.
    low, high = full(15) - BEST, full(16) + BEST
    separation = (low / 2 - BEST) / 2
    assert separation > 4 * BEST
    left, right = low + separation, (16 + high) / 2
    assert left >= 5 and right <= 15
    gap = full(5) - full(Q(13, 3))
    assert gap == Q(11, 18)
    assert (gap - Q(5, 18)) / 4 == BEST
    return table, dict(
        input_left=str(low),
        input_right=str(high),
        separation=str(separation),
        intermediate_left=str(left),
        intermediate_right=str(right),
        required_gap=str(gap),
        flat_slope_bound="5/18",
        optimal_error=str(BEST),
        unit_error=str(BEST / 16),
    )


def grid(n):
    if type(n) is not int or n <= 0:
        raise ValueError("Expected a positive number of intervals")
    slope = 1 + Q(11, 12)
    lower = max(Q(0), BEST / 16 - slope / (2 * n))
    return dict(intervals=n, samples=n + 1, lower=str(lower), value=float(lower))


def run():
    if not __debug__:
        raise RuntimeError("Proof checks require assertions")
    table, proof = certificate()
    out = OUT / "root_floor"
    out.mkdir(exist_ok=True)
    write_csv(out / "knots.csv", table)
    write_json(out / "bound.json", proof)
    write_csv(out / "grid.csv", [grid(2**k) for k in range(5, 17)])
    write_json(
        out / "manifest.json",
        dict(
            sources={str(Path(__file__).relative_to(ROOT)): file_hash(Path(__file__))},
            files={f: file_hash(out / f) for f in ("knots.csv", "grid.csv", "bound.json")},
        ),
    )
    print(proof)


if __name__ == "__main__":
    run()
