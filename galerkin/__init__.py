"""Polynomial observables represented by their mean and Legendre derivative coefficients."""

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import legder, leggauss, legint, legvander
from scipy.linalg import expm


@lru_cache(maxsize=32)
def basis(m):
    if type(m) is not int or m < 1:
        raise ValueError("At least one derivative mode is required")
    # Normalized for the probability measure dx / 2 on [-1,1].
    basis = np.diag(np.sqrt(2 * np.arange(m) + 1))
    primitive = legint(basis, axis=0)
    primitive[0] = 0
    x, weights = leggauss(m + 2)
    return basis, legder(basis, axis=0), primitive, x, weights


def encode(x, m):
    x = np.asarray(x, dtype=float)
    if not np.all(np.abs(x) <= 1):
        raise ValueError("Initial states must lie in [-1,1]")
    rows = np.ones((*x.shape, m + 1))
    rows[..., 1:] = legvander(x.ravel(), m).reshape(*x.shape, m + 1) @ basis(m)[2]
    return rows


def generator(u, m, *, rate=2.0, cubic=0.0, absolute=0.0):
    """Return the lifted generator for rate*r + absolute*r*|r| + cubic*r^3."""
    scalars = (u, rate, cubic, absolute)
    if not np.isfinite(scalars).all() or not -1 <= u <= 1 or rate <= 0 or min(cubic, absolute) < 0:
        raise ValueError("Require an admissible drive and a contracting field")
    b, deriv, _, x, weights = basis(m)
    g = np.zeros((m + 1, m + 1))
    cuts = [(-1, u), (u, 1)] if absolute else [(-1, 1)]
    for left, right in cuts:
        if left == right:
            continue
        points = (left + right + (right - left) * x) / 2
        w = (right - left) * weights / 4
        v = legvander(points, m - 1) @ b
        d = legvander(points, len(deriv) - 1) @ deriv
        r = u - points
        field = r * (rate + absolute * np.abs(r) + cubic * r * r)
        slope = -rate - 2 * absolute * np.abs(r) - 3 * cubic * r * r
        g[0, 1:] += (w * field) @ v
        # Integration by parts keeps the symmetric part free of high-mode derivatives.
        drift = (v.T * (w * field)) @ d
        g[1:, 1:] += (drift - drift.T + (v.T * (w * slope)) @ v) / 2
    ends = np.array([-1.0, 1.0])
    boundary = legvander(ends, m - 1) @ b
    r = u - ends
    flux = r * (rate + absolute * np.abs(r) + cubic * r * r)
    g[1:, 1:] += (boundary.T * (ends * flux / 4)) @ boundary
    return g


def transition(g, duration):
    """Augment the row state by the time integral of its terminal coordinate."""
    if not np.isfinite(duration) or duration < 0:
        raise ValueError("Expected a nonnegative duration")
    g = np.asarray(g, dtype=float)
    if g.ndim != 2 or g.shape[0] != g.shape[1] or len(g) < 2 or not np.isfinite(g).all():
        raise ValueError("Invalid lifted generator")
    a = np.zeros((len(g) + 1, len(g) + 1))
    a[:-1, :-1] = g
    a[1, -1] = 1
    return expm(duration * a)
