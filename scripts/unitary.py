"""Fit a continuous orthogonal update to delayed scalar labels, with or without a field."""

from functools import lru_cache

import numpy as np
from scipy.linalg import schur

from harness.storage import require
from scripts import readout_map as maps
from scripts.endpoint import crop, waves
from scripts.readout_shared import real_features

BAND = 4
K = waves(BAND)
DIM = len(K)
HALF = DIM // 2
CUT = 0.001
TIED = ("drift", "fluid2", "fluid4", "field2", "field4", "reference")
MODELS = ("free", "diagonal", *TIED)
NORMALIZE = ("field2", "field4", "reference")


@lru_cache(maxsize=1)
def transform():
    # Real basis ordered as constant, positive cosine waves, positive sine waves.
    eye = np.eye(DIM, dtype=complex)
    pos, neg = eye[:, HALF + 1 :], eye[:, HALF - 1 :: -1]
    return np.column_stack(
        (eye[:, HALF], (pos + neg) / np.sqrt(2), (pos - neg) / (1j * np.sqrt(2)))
    )


def real(a):
    require(np.max(np.abs(a.imag)) < 1e-9 and np.isfinite(a).all(), "Broken reality condition")
    return a.real


def orthogonal_fit(a, b, cut=CUT):
    """Least squares for a skew matrix annihilating the constant. Truncate by pair norm."""
    x, y = a[1:], b[1:]
    require(a.shape == b.shape and x.ndim == 2 and len(x) >= x.shape[1] >= 2, "Wrong moments")
    U, sv, _ = np.linalg.svd(x, full_matrices=True)
    g = np.pad(sv**2, (0, len(x) - len(sv)))
    den = g[:, None] + g
    use = den > cut**2 * den[0, 1]
    r = y @ x.T
    num = U.T @ (r - r.T) @ U
    skew = np.divide(num, den, out=np.zeros_like(num), where=use)
    G = U @ skew @ U.T
    return np.pad((G - G.T) / 2, ((1, 0), (1, 0))), np.triu(use, 1).sum(), sv


def infer_velocity(a, b, band, fluid):
    q = waves(band)
    delta = K[:, None] - q
    valid = (abs(delta) <= BAND).all(axis=2)
    idx = (delta + BAND) @ np.array([2 * BAND + 1, 1])
    mean = a[np.where(valid, idx, HALF)] * valid[..., None]
    G = 2j * np.pi * mean[..., None] * delta[:, :, None, :]
    mat = G.swapaxes(1, 2).reshape(b.size, len(q), 2)
    if fluid:
        axis = (
            1j
            * np.column_stack((-q[:, 1], q[:, 0]))
            / np.maximum(1, np.linalg.norm(q, axis=1, keepdims=True))
        )
        center = len(q) // 2
        edges = np.arange(len(q)) != center
        projected = (mat[:, edges] * axis[edges]).sum(axis=-1)
        A = np.column_stack((mat[:, center], projected))
    else:
        A = mat.reshape(b.size, -1)
    coef, _, rank, sv = np.linalg.lstsq(A, b.ravel(), rcond=CUT)
    if fluid:
        beta = axis.copy()
        beta[center] = coef[:2]
        beta[edges] *= coef[2:, None]
    else:
        beta = coef.reshape(-1, 2)
    np.testing.assert_allclose(beta, beta[::-1].conj(), atol=1e-10, rtol=1e-9)
    beta = (beta + beta[::-1].conj()) / 2
    beta /= max(1, np.linalg.norm(beta) / 3)
    return beta.reshape(2 * band + 1, 2 * band + 1, 2), rank, sv


def operator(beta):
    """Galerkin restriction of v dot grad, acting on complex Fourier coefficient columns."""
    p = K[:, None] - K[None] + 2 * BAND
    table = crop(beta, 2 * BAND)
    return 2j * np.pi * (table[p[..., 0], p[..., 1]] * K[None]).sum(-1)


def fit(coeff, model):
    require(model in MODELS and coeff.shape == (13, 13, 14), "Wrong estimator")
    w, d = maps.tests(13, 8)
    f = maps.flatten(crop(coeff, BAND))
    a, b = f @ w.T, -(f @ d.T)
    U = transform()
    x, y = real(U.conj().T @ a), real(U.conj().T @ b)
    saved = {}
    if model == "free":
        raw, rank, sv = orthogonal_fit(x, y)
    else:
        if model == "diagonal":
            power = np.sum(abs(a) ** 2, axis=1)
            use = power > CUT**2 * np.max(power[HALF + 1 :])
            rate = (a.conj() * b).imag.sum(axis=1)
            rate = np.divide(rate, power, out=np.zeros_like(rate), where=use)
            L = np.diag(0.5j * (rate - rate[::-1]))
            rank, sv = use[HALF + 1 :].sum(), np.sqrt(power[HALF + 1 :])
        else:
            if model == "reference":
                beta, info = maps.field(coeff)
                rank, sv = info["rank"], info["sv"]
            else:
                width = 0 if model == "drift" else int(model[-1])
                beta, rank, sv = infer_velocity(a, b, width, model.startswith("fluid"))
            saved["velocity"] = beta
            L = operator(beta)
        raw = real(U.conj().T @ L @ U)
    G = (raw - raw.T) / 2
    saved.update(generator=G, singular=sv, rank=rank, residual=raw @ x - y, compression=raw - G)
    return G, saved


class Step:
    """Apply exp(tG) from the right to rows, using real two-dimensional rotations."""

    def __init__(self, G):
        require(G.shape == (DIM, DIM) and np.isfinite(G).all(), "Invalid generator")
        np.testing.assert_allclose(G + G.T, 0, rtol=0, atol=1e-11)
        T, self.basis = schur(G)
        self.i = np.flatnonzero(abs(T.diagonal(1)) > 1e-12)
        require((np.diff(self.i) > 1).all(), "Overlapping rotations")
        self.rate = T[self.i, self.i + 1]
        check = np.zeros_like(T)
        check[self.i, self.i + 1] = self.rate
        np.testing.assert_allclose(
            self.basis @ (check - check.T) @ self.basis.T, G, atol=1e-10, rtol=1e-11
        )

    def __call__(self, z, t):
        u = z @ self.basis
        phi = t[:, None] * self.rate
        c, s = np.cos(phi), np.sin(phi)
        a, b = u[:, self.i], u[:, self.i + 1]
        u[:, self.i], u[:, self.i + 1] = c * a - s * b, s * a + c * b
        return u @ self.basis.T


def indices(k):
    return 1 + np.flatnonzero((abs(K[HALF + 1 :]) <= k).all(1))


SENSOR = np.r_[0, indices(2), HALF + indices(2)]
AXES = 1 + np.flatnonzero(np.sum(abs(K[HALF + 1 :]), axis=1) == 1)[::-1]


def position(z):
    return np.arctan2(z[:, HALF + AXES], z[:, AXES]) / (2 * np.pi)


def run(inputs, steps, refresh=False, held=False):
    require(len(steps) == 2 and inputs.ndim == 3 and inputs.shape[-1] == 5, "Invalid command setup")
    z = real_features(inputs[:, 0, :2].astype(float), BAND)
    cmd, t = inputs[..., 2], inputs[..., 4].astype(float)
    require(np.isin(cmd, (0, 1)).all() and (t > 0).all(), "Invalid schedule")
    if held and not refresh:
        require((cmd == cmd[:, :1]).all(), "Cannot merge different commands")
        t = t.sum(1, keepdims=True)
    for j in range(t.shape[1]):
        for c, step in enumerate(steps):
            ix = cmd[:, j] == c
            if ix.any():
                z[ix] = step(z[ix], t[ix, j])
        if refresh:
            z = real_features(position(z), BAND)
    require(np.isfinite(z).all(), "Nonfinite state")
    return z


def decode(z, read):
    if read in ("linear", "refresh"):
        return z[:, SENSOR]
    if read == "ratio":
        return z[:, SENSOR] / np.maximum(z[:, :1], 0.2)
    require(read == "end", "Unknown readout")
    return real_features(position(z), 2)
