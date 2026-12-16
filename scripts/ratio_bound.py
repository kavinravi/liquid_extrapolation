"""Certify the clean normalized forecast on continuous ranges using rational arithmetic."""

from fractions import Fraction as Q
from functools import lru_cache

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from harness.storage import require

BOX = (Q("0.8"), Q(2), Q("2.8"), Q("5.4"))
MARGIN = Q(1, 50)


@lru_cache(None)
def step(k, x):
    """Enclose the k-stage step by truncating the positive series for exp(x)."""
    require(isinstance(x, Q) and 1 <= k <= 3 and 0 < x <= 4, "Outside design")
    a = p = z = Q(1)
    next_order = 33
    for j in range(1, next_order):
        a = a * x / j
        z += a
        if j < k:
            p += a
    high = z + (a * x / next_order) / (1 - x / (next_order + 1))
    unit = 10**14
    return (Q(((z - p) * unit) // z, unit), Q(((high - p) * unit) // high + 1, unit))


def ratio(a, b):
    require(a[0] > 0 and b[0] > 0, "Nonpositive step")
    return a[0] / b[1], a[1] / b[0]


@lru_cache(None)
def at(k, s, f, age):
    return ratio(step(k, f * age), step(k, s * age))


def corner(k, d, s, f):
    # The fast-to-slow step ratio increases with delay.
    def limits(t):
        return at(k, s, f, Q(t) - d[0])[0], at(k, s, f, Q(t) - d[1])[1]

    q, p, u = map(limits, (".30", ".40", ".67"))
    return q, p, ratio(q, p), ratio(q, u), ratio(p, u)


def margins(k, d, box):
    """Return usable lower bounds when positive. Refine all other boxes."""
    a, b, low, high = box
    qa, pa, ra, _, _ = corner(k, d, b, low)
    qb, _, rb, qf, pf = corner(k, d, a, high)
    stable = (qa[0] - 1 / pa[0] - 9 * (rb[1] - 1)) / ((1 + qb[1]) * (1 + 1 / pa[0]))
    switch = (9 * (ra[0] - 1) - qf[1] + 1 / pf[1]) / (2 * (1 + qf[1]))
    return stable, switch


def cover(k, d, box=BOX, depth=0):
    a, b, low, high = box
    require(0 < a <= b < low <= high and depth <= 28, "Unproved box")
    x, y = margins(k, d, box)
    if min(x, y) > MARGIN:
        yield depth, (b - a) * (high - low), x, y
        return
    if b - a >= high - low:
        mid = (a + b) / 2
        parts = ((a, mid, low, high), (mid, b, low, high))
    else:
        mid = (low + high) / 2
        parts = ((a, b, low, mid), (a, b, mid, high))
    for child in parts:
        yield from cover(k, d, child, depth + 1)


def certificate():
    for k in (1, 2, 3):
        leaves = []
        for i in range(32):
            slab = list(cover(k, (Q(i, 160), Q(i + 1, 160))))
            require(sum(r[1] for r in slab) == Q("3.12"), "Uncovered rates")
            leaves.extend(slab)
        depth, _, st, sw = zip(*leaves, strict=True)
        require(min(*st, *sw) > MARGIN, "Incomplete proof")
        yield dict(
            stages=k,
            leaves=len(st),
            depth=max(depth),
            stable=str(min(st)),
            switch=str(min(sw)),
            stable_bound=float(min(st)),
            switch_bound=float(min(sw)),
        )


if __name__ == "__main__":
    rows = list(certificate())
    write_csv(OUT / "ratio_bound.csv", rows)
    for r in rows:
        print(
            r["stages"], r["leaves"], r["depth"], r["stable_bound"], r["switch_bound"]
        )
