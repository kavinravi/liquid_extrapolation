"""Best uniform error over any positive mixture of fixed-rate responses on four samples."""

from fractions import Fraction as F

from harness.storage import require
from scripts.rate_floor import differences


def bank(values, i, j):
    """Enclose the infimum at integer times 0, 1, i, j. See notes/rate_cone.md."""
    require(
        type(i) is int and type(j) is int and 1 < i < j,
        "Expected 1 < i < j with integer times",
    )
    a, b, c, d = map(F, values)
    u, v, w = differences([a, b, c, d] if d >= a else [-a, -b, -c, -d])
    require(min(u, v, w) >= 0, "Nonmonotone response")
    p, q, s = (u + v) / i, (v + w) / (j - 1), (u + v + w) / j
    if q >= p:
        if q <= u:
            e = ((i - 1) * q - v) / 2
        elif p >= s:
            e = (p - u) / 2
        else:
            e = max(s - u, i * (s - p)) / 2
        return e, e
    if q == 0:
        return F(0), F(0)
    chord = max(F(0), ((i - 1) * q - v) / 2)
    # The signed one-rate error decreases with the equalizing node z.
    # Compare at dyadic rationals by cross multiplication, without floating point.
    target = (v + w) / (u + v)
    left, right = F(0), F(1)
    for _ in range(48):
        z = (left + right) / 2
        if z - z**j < target * (1 - z**i):
            left = z
        else:
            right = z

    def error(z):
        if z == 1:
            return max(chord, (p - u) / 2)
        return max(chord, ((u + v) * (1 - z) / (1 - z**i) - u) / 2)

    return error(right), error(left)
