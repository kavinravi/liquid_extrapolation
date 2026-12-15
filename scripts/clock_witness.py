"""A dimension-independent obstruction for commuting affine transitions."""

import math
from fractions import Fraction as F
from functools import cache

import numpy as np

from src.pilot import ROOT
from study.run import file_hash, write_json
from volume import LAWS, flux, reference

WORDS = ((0, 0, 0, -1, 1), (-1, 0, 1, 0, 0))
SCALE = 2**112


def schedules():
    x = np.ones((4, 31, 3))
    x[:, :25, 2] = 1 / 8
    x[:, 25:, 2] = 1 / 32
    x[:, :17, 0] = 0
    x[:, 17:25, 0] = np.array([-1, -1, 1, 1])[:, None]
    x[:, 25:30, 0] = WORDS * 2
    x[:, -1, 0] = 0
    return x


@cache
def decay(dt):
    """Alternating Taylor series encloses exp(-2 dt)."""
    assert 0 < dt <= F(1, 2)
    term = total = F(1)
    for i in range(1, 33):
        term *= -2 * dt / i
        total += term
    return total - term, total


def positive(e, a, law, upper):
    if law == "linear":
        return e * a
    if law == "abs":
        return e * a / (1 + 3 * e * (1 - a))
    assert law == "cubic"
    radicand = 1 + 3 * e**2 * (1 - a**2)
    k = math.isqrt(math.floor(SCALE**2 * radicand))
    return e * a * SCALE / (k if upper else k + 1)


def enclosure(inputs, law):
    """Propagate outward-rounded endpoints using monotonicity in the starting state."""
    z = [F(0), F(0)]
    for u, _, dt in inputs:
        d = F(u)
        for side in (0, 1):
            e = z[side] - d
            upper = bool(side) != (e < 0)
            bound = positive(abs(e), decay(F(dt))[upper], law, upper)
            v = d + (-bound if e < 0 else bound)
            z[side] = F((math.ceil if side else math.floor)(SCALE * v), SCALE)
        assert z[0] <= z[1] and z[1] - z[0] < F(1, 10**28)
    return z


def evidence():
    assert sorted(WORDS[0]) == sorted(WORDS[1])
    x = schedules()
    rows = {}
    for law in LAWS:
        y = flux(x, reference(x, law))
        assert (y[:, 16] == 1).all()
        gap = y[::2, -1] - y[1::2, -1]
        rows[law] = dict(last=y[:, -1].tolist(), differences=gap.tolist())
        if law == "linear":
            assert abs(gap[0] - gap[1]) < 1e-12
            continue
        a, b, c, d = [enclosure(path, law) for path in x]
        # The separation shrinks over the final query, so its endpoint gives a lower bound.
        first, second = F(3, 5) * (a[0] - b[1]), F(3, 5) * (d[0] - c[1])
        assert 0 < first < gap[0] and 0 < second < -gap[1]
        floors = dict(affine=(first + second) / 4, projection=min(first, second) / 2)
        rows[law]["lower_bounds"] = {k: math.floor(v * 10**7) / 10**7 for k, v in floors.items()}
        rows[law]["endpoints"] = [[str(v) for v in pair] for pair in (a, b, c, d)]
    return rows


if __name__ == "__main__":
    data = evidence()
    dest = ROOT / "results/sweeps/clock_witness"
    dest.mkdir(exist_ok=True)
    write_json(
        dest / "result.json",
        dict(
            schedules=schedules().tolist(),
            results=data,
            sources={
                p: file_hash(ROOT / p) for p in ("scripts/clock_witness.py", "volume/__init__.py")
            },
        ),
    )
    for law, row in data.items():
        print(law, row["differences"], row.get("lower_bounds"))
