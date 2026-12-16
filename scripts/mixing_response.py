"""Paired starts and replacement words for evaluating command dependence."""

from math import comb

import numpy as np
from scipy.special import j0, jv

from harness.storage import require
from scripts.mixing_walk import characteristic

CASES = 1024
LENGTHS = (2, 4, 8, 16, 24, 32)
INTERVENE = (4, 16, 32)
BLIND = ("start", "fixed_id", "axes", "radii")
CONTROLS = (*BLIND, "additive")


def sample(seed, A, n=CASES):
    """Each row holds a pair of words with the same reset and terminal question."""
    rng = np.random.default_rng([59611, seed])
    length = max(LENGTHS)
    x = np.zeros((n, 2, length, 12))
    x[:, :, 0, :2] = rng.uniform(-np.pi, np.pi, (n, 1, 2))
    x[..., 2:6] = np.eye(4)[rng.integers(4, size=(n, 2, length))]
    z = rng.standard_normal((n, 2, length, 6))
    x[..., 6:8] = A * z[..., :2] / np.linalg.norm(z, axis=-1, keepdims=True)
    x[..., 8:10] = np.eye(2)[rng.integers(2, size=(n, 1, 1))]
    x[..., 10] = rng.uniform(-np.pi, np.pi, (n, 1, 1))
    x[..., 11] = 1
    return x, {t: rng.integers(t, size=n) for t in INTERVENE}


def swap(x, ids):
    n = len(x)
    cube = np.arange(16)[:, None] >> np.arange(4) & 1
    words = {"pair": x.reshape(-1, *x.shape[2:])}
    for t, pos in ids.items():
        other = x[:, 0, :t].copy()
        other[np.arange(n), pos] = x[np.arange(n), 1, pos]
        words[f"one{t}"] = other
    y = x[np.arange(n)[:, None, None], cube, np.arange(4)]
    words["cube"] = y.reshape(-1, 4, 12)
    return words


def initial(x):
    i = x[..., 2:6].argmax(2) // 2
    j = x[:, 0, 8:10].argmax(1)
    row = np.arange(len(x))
    return i != j[:, None], x[row, 0, 1 - j], x[row, 0, j] + x[:, 0, 10]


def predict(x, A, theta):
    """Conditional means for successively richer information. The additive oracle knows theta."""
    moved, held, a = initial(x)
    start = np.sqrt(2) * np.cos(a[:, None])
    phi = float(characteristic(np.asarray(A)))
    q = (1 + phi) / 2
    t = np.arange(1, x.shape[1] + 1)
    u, v = x[:, :, 6:8].transpose(2, 0, 1)
    radius = np.hypot(u, v)
    res = dict(
        start=start * q**t,
        fixed_id=np.broadcast_to(start * q**4, moved.shape),
        axes=start * phi ** moved.cumsum(1),
        radii=start * np.where(moved, j0(radius), 1).cumprod(1),
    )
    b = held[:, None] + theta[x[..., 2:6].argmax(2)] + np.arctan2(v, u)
    # Pair positive and negative harmonics of the known displacement.
    weights = np.arange(1, 25)
    base = (phi + characteristic(A * weights)) / 2
    series = (j0(radius) * q ** (t - 1)).astype(complex)
    for mode, multiplier in zip(weights, base, strict=True):
        phase = np.exp(1j * mode * b)
        series += jv(mode, radius) * multiplier ** (t - 1) * (phase + (-1.0) ** mode * phase.conj())
    known = np.sqrt(2) * np.real(series * np.exp(1j * a[:, None]))
    mark = np.where(moved, known, start * q ** (t - 1))
    out = res["start"].copy()
    acc = 0.0
    for i in range(len(t)):
        acc = q * acc + (mark[:, i] - res["start"][:, i])
        out[:, i] += acc
    return res | dict(additive=out)


def walsh(y):
    n = len(y)
    z = y.copy().reshape(n, -1)
    size = z.shape[1]
    require(size == 16, "Expected a four-cube")
    for w in (1, 2, 4, 8):
        blocks = z.reshape(n, -1, 2, w)
        a = blocks[:, :, 0].copy()
        b = blocks[:, :, 1].copy()
        blocks[:, :, 0] = (a + b) / 2
        blocks[:, :, 1] = (a - b) / 2
    return z


def spectrum(p, q):
    value = (walsh(p) * walsh(q)).mean(0)
    energy = [sum(v for i, v in enumerate(value) if i.bit_count() == t) for t in range(5)]
    result = np.array(
        [
            2**j * sum((-1) ** (k - j) * comb(k, j) * energy[k] for k in range(j, 5))
            for j in range(5)
        ]
    )
    require(abs(result.sum() - np.mean(p * q)) < 1e-11, "Inconsistent interaction sum")
    return result


def measurements(tag, y, p):
    n = len(y["pair"]) // 2
    rows = []
    for t in LENGTHS:
        target, fit = (u["pair"][:, t - 1].reshape(n, 2) for u in (y, p))
        truth = float(np.mean(target**2))
        mse = np.mean((fit - target) ** 2)
        for kind in ("pair", "one") if t in INTERVENE else ("pair",):
            if kind == "pair":
                yt, pt = target[:, 1], fit[:, 1]
            else:
                yt, pt = (u[f"one{t}"][:, -1] for u in (y, p))
            a, b = target[:, 0] - yt, fit[:, 0] - pt
            power = np.mean(a * a) / 2
            sensitivity = np.mean(b * b) / 2
            aligned = np.mean(a * b) / 2
            unexplained = np.mean((b - a) ** 2) / 2
            require(
                power > 0 and np.isclose(power + sensitivity - 2 * aligned, unexplained),
                "Invalid response energy",
            )
            rows.append(
                tag
                | dict(
                    t=t,
                    changed=kind,
                    truth=truth,
                    mse=mse,
                    target=power,
                    predicted=sensitivity,
                    cross=aligned,
                    error=unexplained,
                    fraction=1 - unexplained / power,
                )
            )
    a, b = (u["cube"][:, -1].reshape(n, 16) for u in (y, p))
    spec = [
        tag | dict(order=i, target=y0, predicted=y1, cross=z0, residual=y0 + y1 - 2 * z0)
        for i, (y0, y1, z0) in enumerate(
            zip(spectrum(a, a), spectrum(b, b), spectrum(a, b), strict=True)
        )
    ]
    return rows, spec
