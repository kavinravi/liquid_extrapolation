"""Choose training spacings with a curvature constraint. See notes/extrapolation_design.md."""

from math import exp, isfinite, log, tanh

from scipy.optimize import brentq


LINEAR = brentq(lambda d: d - 2 * (1 + exp(-d / 2)), 2, 3)
INTERIOR = brentq(lambda d: d - 4 / tanh(d / 4), 4, 5)
THRESHOLD = (1 + exp(INTERIOR / 2)) / (2 * INTERIOR)


def locations(limit, lam):
    """Minimize V + lam B. The horizon affects this pair only through lam."""
    if lam == 0:
        x, y = 0.0, LINEAR
    elif lam < THRESHOLD:
        x = 0.0

        def right(t):
            return (exp(t / 2) * (t - 2) - 2) / t**2 - lam

        y = brentq(right, 2, 5)
    else:
        x = 2 * log(lam / THRESHOLD)
        y = x + INTERIOR
    if y <= limit:
        return x, y

    def left(t):
        return 2 * (exp(limit / 2) + exp(t / 2)) + (limit - t) * exp(t / 2) - lam * (limit - t) ** 2

    return (0.0 if left(0) >= 0 else brentq(left, 0, limit)), limit


def weights(length, x, y):
    return ((y - length) / (y - x), (length - x) / (y - x))


def costs(length, x, y):
    u, v = weights(length, x, y)
    return (length - x) * (length - y) / 2, -u * exp(x / 2) + v * exp(y / 2)


def design(length, limit, curvature, effort, variance):
    """Return locations and dual parameter for a positive base variance and limited support."""
    if not (
        all(map(isfinite, (length, limit, curvature, effort, variance)))
        and 0 < limit < length
        and curvature >= 0
        and effort > 0
        and variance > 0
    ):
        raise ValueError("Invalid clock design constraints")
    ratio = curvature**2 * effort / variance

    def fixed(lam):
        b, v = costs(length, *locations(limit, lam))
        return lam - ratio * b / v

    lam = brentq(fixed, 0, ratio * length**2 / 2) if ratio else 0.0
    return (*locations(limit, lam), lam)
