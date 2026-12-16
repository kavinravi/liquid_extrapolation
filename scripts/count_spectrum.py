"""Bound worst-case transfer on all nonempty subsets of eight positive lengths."""

import math
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT

H = 16
UNIT = 1024


@lru_cache(None)
def basis(n):
    """Bernstein coefficients of S_n on [-1,1], scaled identically for all n."""
    d = H - 1
    prev, cur = [1] + [0] * d, [-1, 2] + [0] * (d - 1)
    power = [n] + [0] * d
    for j in range(1, n):
        power = [v + 2 * (n - j) * w for v, w in zip(power, cur, strict=True)]
        prev, cur = cur, [4 * (cur[k - 1] if k else 0) - 2 * cur[k] - prev[k] for k in range(d + 1)]
    scale = math.factorial(d)
    return tuple(
        sum(power[j] * math.comb(k, j) * (scale // math.comb(d, j)) for j in range(k + 1))
        for k in range(d + 1)
    )


def combination(offsets):
    return tuple(map(sum, zip(*(basis(abs(j)) for j in offsets), strict=True)))


def split(row):
    a, b = [], []
    while row:
        a.append(row[0] << (len(row) - 1))
        b.append(row[-1] << (len(row) - 1))
        row = tuple(x + y for x, y in zip(row[:-1], row[1:], strict=True))
    return tuple(a), tuple(reversed(b))


def bracket(num, den, unit=UNIT):
    best = Fraction(num[-1], den[-1])
    upper = best
    pending = [(num, den, 0)]
    nodes = 0
    while pending:
        n, d, depth = pending.pop()
        nodes += 1
        require(depth <= 60 and min(d[0], d[-1]) > 0, "Unsafe denominator")
        best = max(best, Fraction(n[0], d[0]), Fraction(n[-1], d[-1]))
        if min(d) > 0 and all(
            (x * best.denominator - y * best.numerator) * unit <= y * best.denominator
            for x, y in zip(n, d, strict=True)
        ):
            upper = max(upper, *(Fraction(x, y) for x, y in zip(n, d, strict=True)))
        else:
            pending.extend((a, b, depth + 1) for a, b in zip(split(n), split(d), strict=True))
    require(0 <= upper - best <= Fraction(1, unit), "Unresolved bracket")
    return best, upper, nodes


def study(lengths):
    diffs = [b - a for a, b in combinations(lengths, 2)]
    g = math.gcd(*diffs)
    label = dict(m=len(lengths), lengths=" ".join(map(str, lengths)), gcd=g)
    if g != 1:
        return label | dict(identified=False), []
    rows = []
    den = combination(diffs)
    for h in range(1, H + 1):
        num = tuple(len(lengths) * v for v in combination(h - k for k in lengths))
        local = Fraction(num[-1], den[-1])
        lo, hi, nodes = bracket(num, den)
        rows.append(label | dict(h=h, local=local, lower=lo, upper=hi, nodes=nodes))
    stats = {k: max(r[k] for r in rows) for k in ("local", "lower", "upper")}
    return label | dict(identified=True, **stats), rows


if __name__ == "__main__":
    summaries = []
    tests = []
    for m in range(1, 9):
        for ks in combinations(range(1, 9), m):
            info, rows = study(ks)
            summaries.append(info)
            tests.extend(rows)
    require(
        len(summaries) == 255 and len(tests) == H * sum(r["identified"] for r in summaries),
        "Wrong number of designs",
    )
    write_csv(OUT / "count_designs.csv", summaries)
    write_csv(OUT / "count_bounds.csv", tests)
    print(len(summaries), len(tests), sum(r["nodes"] for r in tests))
