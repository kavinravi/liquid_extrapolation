"""Exact coefficients for an interpolation with 2m calls to a fixed one-step map."""

from fractions import Fraction
from math import comb


def choose(t, n):
    """Polynomial binomial coefficient, also at noninteger arguments."""
    value = Fraction(1)
    for j in range(n):
        value *= Fraction(t - j) / (j + 1)
    return value


def cardinal(x, m, j, *, summed=False):
    """Lagrange basis on 0 through m-1, or its polynomial sum up to x-1."""
    return sum((-1) ** (k - j) * comb(k, j) * choose(x, k + int(summed)) for k in range(j, m))


def tableau(t, m):
    """Return stage nodes, strictly lower triangular rows, and final weights."""
    t = Fraction(t)
    if type(m) is not int or m < 1 or abs(t - m) > 1:
        raise ValueError("Need a positive integer m and a multiplier within one of m")
    n = 2 * m
    mass = [choose(t, j) * choose(n - t, m - j) / comb(n, m) for j in range(m + 1)]
    left = [sum(mass[j + 1 :]) for j in range(m)]
    b = left + left[::-1]
    c = [Fraction(j) for j in range(m)] + [t - m + j for j in range(m)]
    rows = [[Fraction(1)] * j for j in range(m)]
    for i in range(m, n):
        right = [b[j] / b[i] for j in range(m, i)]
        row = [
            cardinal(c[i], m, k, summed=True)
            - sum(a * cardinal(c[j], m, k) for j, a in enumerate(right, m))
            for k in range(m)
        ]
        rows.append(row + right)
    return c, rows, b


def apply(delta, x, t, m):
    """Evaluate with exact coefficients and inputs that support scalar rational arithmetic."""
    _, rows, b = tableau(t, m)
    stages = []
    for row in rows:
        state = x + sum(a * y for a, y in zip(row, stages, strict=True))
        stages.append(delta(state))
    return x + sum(a * y for a, y in zip(b, stages, strict=True))
