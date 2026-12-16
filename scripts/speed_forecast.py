"""A switch with uncertain translation time, an unknown shear, and an observed cosine."""

from functools import lru_cache

import numpy as np
from scipy.special import j0, jv

from harness.storage import require
from scripts import readout_decoder as decoder


def systems(seed):
    rng = np.random.default_rng([53821, seed])
    a, p = rng.uniform(0, 2 * np.pi, 2)
    return (
        np.exp(-1j * a),
        rng.uniform(0.8, 1.2) * np.exp(-1j * p),
        rng.choice([-1, 1]) * rng.uniform(0.9, 1.1),
    )


def generate(seed, n, law, split):
    rng = np.random.default_rng([53827, seed, split])
    x, y = rng.uniform(0, 2 * np.pi, (2, n))
    t = rng.uniform(1, 2, n)
    sensor, q, _ = law
    labels = (sensor * np.exp(1j * (x + t * np.real(q * np.exp(1j * y))))).real
    # Same starts and durations in the two commands, no intermediate readings.
    return np.column_stack(
        (x, y, t, (sensor * np.exp(1j * x)).real.astype("f"), labels.astype("f"))
    )


def basis(x):
    return np.column_stack((np.cos(x), -np.sin(x)))


def fit(data):
    x, y, t, f, g = data.T
    alpha = np.linalg.lstsq(basis(x), f, rcond=None)[0]
    z = t[:, None] * basis(y)
    v = np.zeros(2)
    path, residual, sv = [], [], []
    for j in range(9):
        phase = x + z @ v
        pred = basis(phase) @ alpha
        jac = basis(phase) @ np.array([-alpha[1], alpha[0]])
        delta, _, rank, s = np.linalg.lstsq(jac[:, None] * z, g - pred, rcond=None)
        require(rank == 2, "Unidentified shear")
        path.append(v)
        residual.append(g - pred)
        sv.append(s)
        if j < 8:
            v = v + delta
    return (
        complex(*alpha),
        complex(*v),
        dict(sensor=alpha, theta=np.stack(path), errors=np.stack(residual), sv=np.stack(sv)),
    )


def held(data, sensor, q):
    x, y, t, f, g = data.T
    predictions = np.stack(
        [(sensor * np.exp(1j * h)).real for h in (x, x + t * (q * np.exp(1j * y)).real)]
    )
    actual = np.stack([f, g])
    rmse = np.sqrt(np.mean((predictions - actual) ** 2, axis=1))
    return predictions, rmse, bool(np.all(rmse < 0.5 * np.sqrt(np.mean(actual**2, axis=1))))


def features(y, q, a, speeds):
    return (q * np.exp(1j * (y[:, None] + a * speeds))).real


def law_transform(t):
    return np.cos(t) * np.sinc(0.1 * t / np.pi)


def spectral(y, sensor, q, a, b, degree=192):
    """Complex coefficient of exp(ix) in the conditional forecast, before taking the real part."""
    k = np.arange(-degree, degree + 1)
    cm = (1j ** (k % 4)) * jv(k, b * abs(q)) * law_transform(k * a)
    return sensor * (np.exp(1j * (y[:, None] + np.angle(q)) * k) @ cm)


def optimal(q, a, b, d, degree=192):
    """L2 projection over starts. Keep nodes fixed, allow signed duration-specific weights."""
    z = b * abs(q)
    k = np.arange(-degree, degree + 1)
    pos = np.exp(1j * a * d)
    gram = j0(z * abs(pos[:, None] - pos))
    target = np.cos(a * d[:, None] * k) @ (jv(k, z) ** 2 * law_transform(k * a))
    weight, _, rank, sv = np.linalg.lstsq(gram, target, rcond=1e-12)
    return weight, dict(rank=rank, sv=sv, rhs=target)


@lru_cache
def design(n, order):
    return decoder.design(n, order)


def decode(phase, sensor, w, L, mass):
    unit = np.exp(1j * phase)
    return sensor * (unit @ w), sensor * (np.exp(1j * (phase @ L.T)) @ mass)


def risks(prediction, mean):
    floor = (1 - abs(mean) ** 2) / 2
    require(np.min(floor) > -2.0e-13, "Invalid conditional mean")
    excess = 0.5 * abs(prediction - mean) ** 2
    return floor, excess
