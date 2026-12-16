"""Rational witnesses for the optimal distribution on training lengths 1 through 8."""

import math
from fractions import Fraction as F
from itertools import combinations

from harness.storage import require
from scripts.compare import write_csv
from scripts.count_spectrum import H, basis, bracket
from scripts.sweep_summary import OUT

SCALE = 10**13
# Integer witnesses from exchange of worst phase pairs. The check uses no optimizer.
WEIGHTS = (
    2962894542178,
    211392199294,
    221868500368,
    223474333057,
    246458001857,
    240901589123,
    246431637704,
    5646579196419,
)
ADVERSARY = (
    (8911963860578, 16, F(1), F(4, 23)),
    (690292000350, 11, F(6007836723027, SCALE), F(1053814488488, SCALE)),
    (235091212863, 13, F(-2449085866580, SCALE), F(1233447049797, SCALE)),
    (162652926209, 16, F(-9098224713722, SCALE), F(435098397858, SCALE)),
)
LENGTHS = range(1, 9)


def weighted(terms):
    return tuple(map(sum, zip(*([w * x for x in basis(abs(n))] for w, n in terms), strict=True)))


def bounds(w=WEIGHTS):
    require(len(w) == 8 and min(w) > 0, "Incomplete distribution")
    points = list(enumerate(w, 1))
    den = weighted((a * b, j - i) for (i, a), (j, b) in combinations(points, 2))
    for h in range(1, H + 1):
        num = weighted((a * sum(w), h - k) for k, a in points)
        lo, hi, nodes = bracket(num, den, 10**12)
        yield dict(h=h, lower=lo, upper=hi, nodes=nodes)


def reward(n, x, L):
    """Normalized loss, derivative and quadratic coefficient as L varies."""
    require(n > 0 and -1 < x <= 1, "Invalid witness")
    a, b = F(1), x
    u, v = F(0), F(1)
    for _ in range(1, n):
        a, b, u, v = b, 2 * x * b - a, v, 2 * x * v - u
    q = F(n**2, 4) if x == 1 else (1 - b) / (2 * (1 - x**2))
    return (1 + b) / 2 - L * v + q * L**2, 2 * q * L - v, q


def enclose(matrix, error):
    """If |M delta| <= error entrywise, bound each |delta| by |M^-1| error."""
    size = len(error)
    rows = [list(row) + [F(i == j) for j in range(size)] for i, row in enumerate(matrix)]
    for i in range(size):
        j = max(range(i, size), key=lambda j: abs(rows[j][i]))
        require(rows[j][i] != 0, "Singular certificate")
        rows[i], rows[j] = rows[j], rows[i]
        rows[i] = [x / rows[i][i] for x in rows[i]]
        for j in range(size):
            if i != j:
                rows[j] = [x - rows[j][i] * y for x, y in zip(rows[j], rows[i], strict=True)]
    for row in rows:
        radius = sum(abs(a) * b for a, b in zip(row[size:], error, strict=True))
        yield F(math.ceil(radius * SCALE), SCALE)


def certificate():
    require(sum(WEIGHTS) == sum(a[0] for a in ADVERSARY) == SCALE, "Wrong mass")
    tests = list(bounds())
    lower = 1 / max(r["upper"] for r in tests)
    dual = [F(0)] * 8
    matrix, witnesses = [], []
    for p, h, x, z in ADVERSARY:
        require(p > 0 and 8 < h <= H, "Invalid query")
        values, grad, curve = zip(*(reward(h - k, x, z) for k in LENGTHS), strict=True)
        matrix.extend((values, grad))
        dual = [a + F(p, SCALE) * b for a, b in zip(dual, values, strict=True)]
        witnesses.append(dict(mass=F(p, SCALE), h=h, x=x, L=z, curvature=max(curve)))
    upper = max(dual)
    require(0 < lower <= upper and 1 / lower - 1 / upper < F(1, 10**9), "Wide duality gap")
    errors = []
    for w in witnesses:
        gap = (upper - lower) / w["mass"]
        # Each feasible design has gradient at most twice sqrt(gap * curvature).
        g = 4 * gap * w["curvature"]
        errors.extend((gap, F(2 * (1 + math.isqrt(int(SCALE**2 * g))), SCALE)))
    allocation = []
    for k, count, d, e in zip(LENGTHS, WEIGHTS, dual, enclose(matrix, errors), strict=True):
        p = F(count, SCALE)
        require(e < p, "Unresolved support")
        allocation.append(dict(k=k, mass=p, radius=e, dual=d))
    return tests, witnesses, allocation, 1 / upper, 1 / lower


if __name__ == "__main__":
    tests, witnesses, allocation, lo, hi = certificate()
    write_csv(OUT / "count_weight_bounds.csv", tests)
    write_csv(OUT / "count_weight_adversary.csv", witnesses)
    write_csv(OUT / "count_weights.csv", allocation)
    print(float(lo), float(hi), float(max(a["radius"] for a in allocation)))
