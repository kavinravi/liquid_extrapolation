"""Decode the same bank of lifted trajectories before or after applying the instrument."""

from functools import lru_cache

import numpy as np

from harness.storage import require
from scripts import readout_paths

TAU = 2 * np.pi


def normalized(d):
    return (d * d - 1.01) / 0.2


@lru_cache
def gaussian(n):
    """An even rule with 2n nodes for the two-interval prior, exact up to degree 4n-1."""
    require(1 <= n <= 64, "Unsupported order")
    v, w = np.polynomial.legendre.leggauss(128)
    # In squared speed, moments through 2n-1 need speed degree at most 4n-2.
    z = normalized(1 + 0.1 * v)
    p = np.polynomial.legendre.legvander(z, n - 1)
    q = np.linalg.qr(np.sqrt(w[:, None] / 2) * p)[0]
    root, vec = np.linalg.eigh(q.T @ (q * z[:, None]))
    d = np.sqrt(1.01 + 0.2 * root)
    return np.r_[d, -d], np.tile(vec[0] ** 2 / 2, 2)


def basis(d, n):
    p = np.polynomial.legendre.legvander(normalized(d), n - 1)
    return np.column_stack((p, d[:, None] * p))


def interpolate(d, v):
    n = len(d) // 2
    require(len(d) == 2 * n and n > 0, "Expected a pair of nodes per level")
    return np.linalg.solve(basis(d, n).T, basis(v, n).T).T


@lru_cache
def design(n, refinement=96):
    d, w = gaussian(n)
    v, mass = readout_paths.rule(refinement)
    require(refinement >= 2 * n, "Reference quadrature too short")
    L = interpolate(d, v)
    np.testing.assert_allclose(mass @ L, w, atol=3e-14, rtol=3e-13)
    return d, w, L, mass


def lift(x, theta, d):
    """Final unwrapped first coordinate, from cumulative A and B times and a bank of offsets."""
    a = x[..., 2] == 0
    u = x[..., 4].astype(float)
    A, B = np.cumsum(a * u, 1), np.cumsum(~a * u, 1)
    phase = x[:, 0, 1, None].astype(float) + theta[1, 1] * (B - u / 2)
    z = x[:, 0, 0, None].astype(float) + theta[0, 0] * A[:, -1:] + theta[1, 0] * B[:, -1:]
    result = np.broadcast_to(z, (len(z), len(d))).copy()
    for k, (c, s) in enumerate(theta[1, 2:].reshape(2, 2), 1):
        scale = np.where(a, 0.0, u * np.sinc(k * theta[1, 1] * u))
        for j in range(a.shape[1]):
            mask = ~a[:, j]
            if mask.any():
                angle = TAU * k * (phase[mask, j, None] + A[mask, j, None] * d)
                result[mask] -= scale[mask, j, None] * (c * np.cos(angle) + s * np.sin(angle))
    return result


def observe(z, alpha):
    return alpha[0] * np.cos(TAU * z) + alpha[1] * np.sin(TAU * z)


def decode(z, alpha, w, L, mass):
    fixed = observe(z, alpha) @ w
    dense = observe(z @ L.T, alpha) @ mass
    return fixed, dense
