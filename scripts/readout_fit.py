"""Weak transport equations for one unknown scalar sensor, with no state targets."""

from functools import lru_cache

import numpy as np
from numpy.polynomial import legendre as leg
from scipy.linalg import cho_factor, cho_solve

from harness.storage import require
from scripts import endpoint as e

AXES = ((1, 0), (0, 1), (1, 1), (1, -1))
TAU = 2 * np.pi


@lru_cache(maxsize=12)
def tests(degree, count):
    """Integrals of compact time weights and derivatives against normalized polynomials."""
    require(count > 0 and degree >= count + 1, "Need all weighted moments")
    z, q = leg.leggauss(degree + 1)
    P = np.eye(count) * np.sqrt(1 + 2 * np.arange(count))
    basis = leg.legval(z, P)
    d = leg.legval(z, leg.legder(P))
    w = 1.5 * (1 - z**2)
    v = -6 * z * basis + 2 * w * d
    weighted = q[:, None] / 2 * e.time_basis(1.5 + z / 2, degree)
    return (basis * w) @ weighted, v @ weighted


class Projection:
    def __init__(self, x, t, band=6, degree=13):
        self.x, self.t, self.band, self.degree = x, t, band, degree
        require(x.shape == (len(t), 2) and np.all((t >= 1) & (t <= 2)), "Wrong design")
        self.design = e.moments(x, t, np.ones((len(t), 1)), 2 * band, 2 * degree)
        self.factor = cho_factor(e.gram(self.design, band, degree), overwrite_a=True)

    def sample(self, y):
        return e.moments(self.x, self.t, y, self.band, self.degree)

    def project(self, sample):
        out = cho_solve(self.factor, sample.reshape(-1, sample.shape[-1]))
        return out.reshape(sample.shape)


def perpendicular(n):
    return np.stack((-n[..., 1], n[..., 0]), -1)


def equation(coeff, axis, count=8, modes=2, band=4):
    """Return a real linear system in the two drifts and cosine/sine coefficient pairs."""
    b = len(coeff) // 2
    n = np.asarray(axis)
    require(
        axis in AXES
        and 0 <= modes <= 2
        and b >= band + modes
        and coeff.ndim == 3
        and coeff.shape[:2] == (2 * b + 1,) * 2,
        "Invalid weak system",
    )
    p = np.arange(-modes, modes + 1)[:, None] * n
    k = e.waves(band)
    w, d = tests(coeff.shape[2] - 1, count)
    diff = k[:, None] - p
    f = coeff[b + diff[..., 0], b + diff[..., 1]]
    gradient = (1j * TAU) * (f @ w.T)[..., None] * diff[:, :, None]
    cols = [gradient[:, modes]]
    for j in range(1, modes + 1):
        u = gradient[:, modes + j] @ perpendicular(n)
        v = gradient[:, modes - j] @ perpendicular(n)
        cols.append(np.stack(((u + v) / 2, (u - v) / (2j)), -1))
    A = np.concatenate(cols, -1).reshape(-1, 2 + 2 * modes)
    y = -(f[:, modes] @ d.T).ravel()
    return np.vstack((A.real, A.imag)), np.r_[y.real, y.imag]


def recover(coeff, *, axes=None, count=8, modes=2, rcond=0.001):
    """Fit one field. If the axis is unknown, choose it by the smallest equation residual."""
    proposals = []
    for n in AXES if axes is None else axes:
        A, b = equation(coeff, n, count, modes)
        U, s, V = np.linalg.svd(A, full_matrices=False)
        k = int(np.sum(s > rcond * s[0]))
        inverse = (V[:k].T / s[:k]) @ U[:, :k].T
        theta = inverse @ b
        require(np.isfinite(theta).all(), "Nonfinite estimate")
        loss = np.linalg.norm(A @ theta - b)
        proposals.append((loss, n, theta, inverse, k, s))
    choice = min(proposals, key=lambda x: x[0])
    tab = np.array([[*n, loss, k, *s, *theta] for loss, n, theta, _, k, s in proposals])
    return choice, tab


def advance(x, t, theta, axis):
    """Exact lift for a shear along the integer direction perpendicular to axis."""
    n = np.asarray(axis)
    v = theta[..., :2]
    d = t[:, None] * v
    m = (theta.shape[-1] - 2) // 2
    if m:
        k = np.arange(1, m + 1)
        shift = (d * n).sum(-1, keepdims=True) * k
        arg = TAU * ((x * n).sum(-1, keepdims=True) * k + shift / 2)
        q = theta[..., 2::2] * np.cos(arg) + theta[..., 3::2] * np.sin(arg)
        d += (t * (q * np.sinc(shift)).sum(-1))[:, None] * perpendicular(n)
    return x + d


def sensor(z, span="three"):
    """Real basis for a common observation at the estimated endpoint."""
    if span == "wide":
        arg = TAU * (z @ e.waves(2)[13:].T)
        return np.column_stack((np.ones(len(z)), np.cos(arg), np.sin(arg)))
    p = np.column_stack((z, z.sum(-1)))
    k = {"one": 1, "two": 2, "three": 3}[span]
    a = TAU * p[:, :k]
    return np.stack((np.cos(a), np.sin(a)), -1).reshape(len(z), 2 * k)


def calibrate(x, t, cmd, y, theta, axes, span):
    z = advance(x, t, theta[cmd], axes[cmd])
    f = sensor(z, span)
    coef, _, rank, sv = np.linalg.lstsq(f, y, rcond=None)
    require(rank == f.shape[1] and np.isfinite(coef).all(), "Invalid sensor design")
    return coef, y - f @ coef, sv


def forecast(inputs, theta, axes, coef, span):
    z = inputs[:, 0, :2].astype(float)
    for a, _, t in inputs[..., 2:].transpose(1, 2, 0):
        j = a.astype(int)
        z = advance(z, t.astype(float), theta[j], axes[j])
    return z, sensor(z, span) @ coef


def residual_step(residual, cmd, theta, axes, inverse, projections, count, method):
    update = []
    for j, p in enumerate(projections):
        obs = p.sample(residual[cmd == j, None])
        if method == "project":
            obs = p.project(obs)
        elif method != "sample":
            raise ValueError(method)
        A, b = equation(obs[..., 0], tuple(axes[j]), count, (theta.shape[1] - 2) // 2)
        update.append(inverse[j] @ (b - A @ theta[j]))
    return np.stack(update)
