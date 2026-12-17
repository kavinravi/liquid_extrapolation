"""Sharp order sensitivity of independent bounded exponential relaxations."""

from fractions import Fraction as F
from itertools import product
from math import inf, nextafter, prod

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT


def words(k, n):
    """Return the signed work in the two orders, without inert guard tokens."""
    if k == 0:
        pair = [F(1, 2), F(-1, 2)]
        yield pair[::-1] + pair * n
        yield pair * (n + 1)
        return
    m = 1 << k
    r, s = F(1, 4), F(1, 4 * m)
    for flip in (0, 1):
        prefix = []
        for i in range(m):
            a = -r if i.bit_count() % 2 == flip else r
            prefix.extend((a, -a, s))
        yield prefix + [r, -r, s, -s] * n


def fluid(job):
    h = F(0)
    for u in job:
        h = max(F(0), min(F(1), h + u))
    return h


def order(k, n):
    """Enclose the largest possible separation over all gates and all channel counts."""
    require(
        type(n) is int and type(k) is int and min(k, n) >= 0,
        "Require a depth and tail count",
    )
    if k == 0:
        x = F(n, n + 1)
        bound = x ** (2 * n) * (1 - x) ** 2
        return x, bound, bound
    if n == 0:
        return F(0), F(1), F(1)
    powers = [1, 1] + [2 << j for j in range(k)]

    def factors(x):
        return prod(1 - x**d for d in powers)

    left, right = F(0), F(1)
    for _ in range(64):
        x = (left + right) / 2
        if sum(d * x**d / (1 - x**d) for d in powers) < 2 * n:
            left = x
        else:
            right = x
    # Use one realizable coordinate for the lower enclosure.
    lo = left ** (2 * n) * factors(left)
    hi = right ** (2 * n) * factors(left)
    return left, lo, hi


def minimax(gap, separation, noise, sensitivity):
    require(min(gap, separation, noise, sensitivity) >= 0, "Invalid constraint")
    return max(0, gap - sensitivity * max(0, separation - 2 * noise)) / 2


def calculate():
    rows = []
    for k, n in product(range(7), (1, 3, 7, 15, 31, 63, 127)):
        x, lo, hi = order(k, n)
        jobs = list(words(k, n))
        a, b = map(fluid, jobs)
        gap = a - b
        require(
            gap == (F(1, 4 << k) if k else F(1, 2))
            and 0 < lo <= hi <= lo * (1 + F(1, 10**15)),
            "Imprecise envelope",
        )
        rows.append(
            dict(
                depth=k,
                tail=n,
                length=len(jobs[0]),
                first=float(a),
                second=float(b),
                gap=float(gap),
                gate=float(x),
                lower=nextafter(float(lo), 0),
                upper=nextafter(float(hi), inf),
                sensitivity_for_half=nextafter(float(gap / (2 * hi)), 0),
                error_1=nextafter(float(minimax(gap, hi, F(0), 1)), 0),
                error_1000=nextafter(float(minimax(gap, hi, F(0), 1000)), 0),
            )
        )
    return rows


if __name__ == "__main__":
    data = calculate()
    write_csv(OUT / "buffer_bound.csv", data)
    print(len(data), "certified pairs")
