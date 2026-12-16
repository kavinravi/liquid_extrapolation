"""Short maps from local registration of time-averaged scalar readings on the initial state."""

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from harness.storage import require
from scripts import endpoint as e, endpoint_grid as grid
from scripts.endpoint_shift import features
from scripts.readout_fit import sensor, tests


def sites(n):
    return np.stack(np.meshgrid(np.arange(n) / n, np.arange(n) / n, indexing="ij"), -1).reshape(
        -1, 2
    )


@lru_cache(maxsize=12)
def windows(degree, h, count):
    """Use compact Legendre weights on [1,2-h], once at each of two time offsets."""
    require(0 < h <= 0.5 and 1 <= count <= degree - 1, "Invalid window")
    z, q = leggauss(degree + 1)
    basis = e.time_basis(1.5 + z / 2, count - 1)
    w = (0.75 * (1 - z**2) * q)[:, None] * basis
    t = 1 + (1 + z) * (1 - h) / 2
    return np.stack([e.time_basis(t + offset, degree).T @ w for offset in (0, h)])


def flatten(coef):
    return coef.reshape(coef.shape[0] ** 2, -1)


def evaluate(x, coef):
    return (features(x, len(coef) // 2) @ flatten(coef)).real


def registration(coeff, n, h, count=8, updates=7, rcond=0.01):
    """Local least squares starts at the identity and estimates a lift, never a wrapped phase."""
    b = len(coeff) // 2
    x = sites(n)
    w, d = windows(coeff.shape[-1] - 1, h, count)
    base, shifted = coeff @ w, coeff @ d
    target = grid.spatial(shifted, n).reshape(-1, count)
    J = flatten(base)[..., None] * (2j * np.pi * e.waves(b)[:, None, :])
    values = np.column_stack((flatten(base), J.reshape(len(J), -1)))
    z = x.copy()
    trace = []
    for j in range(updates + 1):
        at = (features(z, b) @ values).real
        delta = target - at[:, :count]
        matrix = at[:, count:].reshape(-1, count, 2)
        U, s, V = np.linalg.svd(matrix, full_matrices=False)
        observed = np.pad(s, ((0, 0), (0, 2 - s.shape[1])))
        trace.append(np.column_stack((z - x, observed, np.linalg.norm(delta, axis=1))))
        if j < updates:
            y = (U.swapaxes(1, 2) @ delta[..., None])[..., 0]
            y = np.divide(y, s, where=s > np.maximum(rcond * s[:, :1], 1e-9), out=np.zeros_like(y))
            step = (V.swapaxes(1, 2) @ y[..., None])[..., 0]
            z += step / np.maximum(1, np.linalg.norm(step, axis=1, keepdims=True) / (3 * h))
            diff = z - x
            z = x + diff / np.maximum(1, np.linalg.norm(diff, axis=1, keepdims=True) / (3 * h))
    require(np.isfinite(z).all(), "Unstable local registration")
    return (z - x).reshape(n, n, 2), np.stack(trace)


def field(coeff, band=2, count=8, rcond=0.001):
    """All spatial modes in each component, with no prescribed sparsity or shear directions."""
    k, p = e.waves(4), e.waves(band)
    b = len(coeff) // 2
    require(b >= 4 + band, "Missing spatial waves")
    w, d = tests(coeff.shape[-1] - 1, count)
    delta = k[:, None] - p
    mean = (coeff @ w.T)[b + delta[..., 0], b + delta[..., 1]]
    y = -(coeff @ d.T)[b + k[:, 0], b + k[:, 1]].ravel()
    matrix = 2j * np.pi * mean[..., None] * delta[:, :, None, :]
    A = matrix.swapaxes(1, 2).reshape(len(y), 2 * len(p))
    v, _, rank, sv = np.linalg.lstsq(A, y, rcond=rcond)
    beta = v.reshape(-1, 2)
    np.testing.assert_allclose(beta, beta[::-1].conj(), atol=3e-11, rtol=1e-9)
    beta = (beta + beta[::-1].conj()) / 2
    beta = beta / max(1, np.linalg.norm(beta) / 3)
    return beta.reshape(2 * band + 1, 2 * band + 1, 2), dict(
        rank=rank, sv=sv, residual=np.linalg.norm(A @ beta.ravel() - y)
    )


def microstep(beta, n, h, steps=2):
    z = x = sites(n)
    size = h / steps
    for _ in range(steps):
        a = evaluate(z, beta)
        b = evaluate(z + size * a / 2, beta)
        c = evaluate(z + size * b / 2, beta)
        d = evaluate(z + size * c, beta)
        z = z + (size / 6) * (a + 2 * b + 2 * c + d)
    return (z - x).reshape(n, n, 2)


def tables(delta, band, steps):
    """Coordinate displacements after j applications of a single recovered short map."""
    n = len(delta)
    require(delta.shape == (n, n, 2) and n > 2 * band and steps >= 3, "Invalid map grid")
    D = grid.spatial(grid.spectral(delta, band), n)
    phi = features(sites(n) + D.reshape(-1, 2), band)
    seq = np.empty((steps + 1, 2 * band + 1, 2 * band + 1, 2), complex)
    seq[0] = 0.0
    for j in range(steps):
        new = D + (phi @ flatten(seq[j])).real.reshape(n, n, 2)
        seq[j + 1] = grid.spectral(new, band)
    require(np.isfinite(seq).all(), "Nonfinite compositions")
    return seq


def advance(z, cmd, duration, maps):
    """Cubic interpolation between the four nearest clock ticks including both endpoints."""
    steps = maps.shape[1] - 1
    b = maps.shape[2] // 2
    require(
        maps.shape == (2, steps + 1, 2 * b + 1, 2 * b + 1, 2)
        and np.all((duration >= 0) & (duration <= 2))
        and np.isin(cmd, [0, 1]).all(),
        "Unsupported query",
    )
    q = duration * (steps / 2)
    left = np.clip(np.floor(q).astype(int) - 1, 0, steps - 3)
    u = q - left
    weights = np.stack(
        (
            (1 - u) * (2 - u) * (3 - u) / 6,
            u * (2 - u) * (3 - u) / 2,
            u * (u - 1) * (3 - u) / 2,
            u * (u - 1) * (u - 2) / 6,
        )
    )
    result = np.zeros_like(z, dtype=float)
    for i in range(0, len(z), 1024):
        ix = slice(i, i + 1024)
        phi = features(z[ix], b)
        for j, w in enumerate(weights):
            coeff = maps[cmd[ix], left[ix] + j].reshape(len(phi), -1, 2)
            result[ix] += w[ix, None] * np.einsum("ij,ijc->ic", phi, coeff).real
    return z + result


def instrument(z, cmd, duration, y, maps):
    features = sensor(advance(z, cmd, duration, maps), "wide")
    coef, _, rank, sv = np.linalg.lstsq(features, y, rcond=None)
    require(rank == features.shape[1], "Unstable calibration")
    return coef, sv, y - features @ coef


def predict(inputs, maps, coef):
    z = inputs[:, 0, :2].astype(float)
    for cmd, _, t in inputs[..., 2:].transpose(1, 2, 0):
        z = advance(z, cmd.astype(int), t.astype(float), maps)
    return z, sensor(z, "wide") @ coef
