"""Sharp finite lower bounds for a linear state under a repeated held command."""

from fractions import Fraction as F
from itertools import product

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT


def differences(y):
    return [b - a for a, b in zip(y[:-1], y[1:], strict=True)]


def kernel(m):
    """Compute H^{-1}(1,-1,...) by orthogonalizing monomials over rational moments."""
    n = (len(m) + 1) // 2
    require(len(m) == 2 * n - 1 and n >= 1, "Odd number of increments required")
    polys = []
    a = [F(0)] * n
    for i in range(n):
        p = [F(0)] * i + [F(1)]
        for q, sq in polys:
            factor = sum(v * m[i + j] for j, v in enumerate(q)) / sq
            for j, v in enumerate(q):
                p[j] -= factor * v
        norm = sum(v * m[i + j] for j, v in enumerate(p))
        require(
            norm > 0 and all(v * (-1) ** (i + j) > 0 for j, v in enumerate(p)),
            "Expected positive moments with alternating orthogonal polynomials",
        )
        polys.append((p, norm))
        sign = sum(v * (-1) ** j for j, v in enumerate(p))
        for j, v in enumerate(p):
            a[j] += v * sign / norm
    require(
        all(sum(m[i + j] * v for j, v in enumerate(a)) == (-1) ** i for i in range(n)),
        "Inexact moment solve",
    )
    return a


def sharp(values):
    """Exact error, attaining sequence and an annihilating polynomial (low power first)."""
    y = list(map(F, values))
    require(len(y) >= 4 and len(y) % 2 == 0, "Require 2d+2 samples")
    direction = 1 if y[-1] > y[0] else -1
    a = kernel([direction * z for z in differences(y)])
    e = 1 / (2 * sum(map(abs, a)))
    fit = [value + direction * e * (-1) ** i for i, value in enumerate(y)]
    z = differences(fit)
    require(
        a[-1]
        and all(sum(z[i + j] * v for j, v in enumerate(a)) == 0 for i in range(len(a))),
        "Attainment failed",
    )
    return e, fit, [v / a[-1] for v in a]


def motion(i, ratio, q):
    """Fraction travelled by a liquid scalar with distance feedback q on the initial gap."""
    v = ratio**i
    return 1 - v / (1 + q * (1 - v))


def quartet(values, i, j):
    """Enclose the best one-exponential sup error on times 0, 1, i, j."""
    a, b, c, d = map(F, values)
    require(
        isinstance(i, int) and isinstance(j, int) and 1 < i < j and c != a,
        "Invalid sampling times or span",
    )
    target = (d - b) / (c - a)
    require(0 < target < F(j - 1, i), "No interior equalizer")
    lo, hi = F(0), F(1)
    for _ in range(48):
        q = (lo + hi) / 2
        if q * (1 - q ** (j - 1)) < target * (1 - q**i):
            lo = q
        else:
            hi = q

    def twice(q):
        return (b - a) - (c - a) * (1 - q) / (1 - q**i)

    x, y = sorted((twice(lo) / 2, twice(hi) / 2))
    return max(F(0), x, -y), max(y, -x)


def sampling():
    from math import floor, ceil

    data = []
    for q, z in product((1, 3, 15), (F(1, 2), F(3, 4), F(15, 16))):
        for i, j in ((2, 3), (2, 16), (4, 64), (6, 128), (10, 256)):
            y = [motion(k, z, q) for k in (0, 1, i, j)]
            a, b = quartet(y, i, j)
            require(b - a < F(1, 10**12), "Imprecise bound")
            if i == 2 and j == 3:
                require(a <= sharp(y)[0] <= b, "Conflicting bounds")
            data.append(
                dict(
                    ratio=str(z),
                    curvature=q,
                    third=i,
                    last=j,
                    lower=floor(a * 10**12) / 10**12,
                    upper=ceil(b * 10**12) / 10**12,
                )
            )
    return data


def main():
    write_csv(OUT / "rate_spacing.csv", sampling())
    records = []
    for d, q, z in product(
        (1, 2, 3, 4, 8, 16), (1, 3, 15), (F(1, 2), F(3, 4), F(15, 16))
    ):
        y = [motion(i, z, q) for i in range(2 * d + 2)]
        e, fit, a = sharp(y)
        records.append(
            dict(
                channels=d,
                ratio=str(z),
                curvature=q,
                points=len(y),
                error=float(e),
                exact=str(e),
                monic=" ".join(map(str, a)),
            )
        )
    write_csv(OUT / "rate_floor.csv", records)
    print(len(records), "exact lower and upper certificates")


if __name__ == "__main__":
    main()
