"""Active experiments for unknown unit velocity fields. Only a scalar measurement is returned."""

import numpy as np

from harness.storage import require
from scripts.curves_fit import WIRINGS


def unit(x):
    """Return a fixed unit vector if an entire noiseless block vanishes."""
    r = np.linalg.norm(x, axis=-1, keepdims=True)
    out = np.zeros_like(x)
    out[..., 0] = 1
    return np.divide(x, r, out=out, where=r > 0)


def complement(v):
    """Householder columns orthogonal to the current velocity."""
    normal = v.copy()
    normal[..., 0] += np.where(v[..., 0] >= 0, 1.0, -1.0)
    n = unit(normal)
    return np.eye(5)[1:] - 2 * n[..., 1:, None] * n[..., None, :]


def counts(n, total, rng):
    require(total >= n, "Insufficient labels for balanced grid")
    result = np.full(n, total // n, dtype=int)
    result[rng.permutation(n)[: total % n]] += 1
    return result


def experiments(k, reset, pulse, j):
    """Build commands and terminal sine contrasts using the same channel layout as the harness."""
    n, t = k.shape
    x = np.zeros((n, t, 15))
    x[:, 0, :2] = reset
    x[:, :, 2:6] = np.eye(4)[k]
    x[:, :, 6:11] = pulse
    x[:, -1, 11:13] = np.eye(2)[j]
    x[:, -1, 13] = -np.pi / 2 - reset[np.arange(n), j]
    x[:, :, 14] = 1
    return x


def wiring(ask):
    k, j, b = np.indices((4, 2, 5)).reshape(3, -1)
    x = experiments(k[:, None], np.zeros((len(k), 2)), np.eye(5)[b, None], j)
    response = ask(x, np.full(len(k), 8)).reshape(4, 2, 5)
    # A query of the fixed coordinate has zero noiseless response.
    score = (response[np.arange(4), WIRINGS] ** 2).sum((1, 2))
    return WIRINGS[np.argmin(score)].copy()


def grid(k, idx, axes, n):
    reset = np.zeros((len(k), 2))
    reset[np.arange(len(k)), axes[k]] = idx * (2 * np.pi / n)
    return reset


def initial(ask, axes, n, total, rng):
    k, idx, b = np.indices((4, n, 5)).reshape(3, -1)
    x = experiments(k[:, None], grid(k, idx, axes, n), np.eye(5)[b, None], 1 - axes[k])
    signal = ask(x, counts(len(x), total, rng)) / np.sqrt(2)
    value = np.arcsin(np.clip(signal, -np.sin(1), np.sin(1)))
    return unit(value.reshape(4, n, 5))


def tangent(value):
    d = np.roll(value, -1, axis=1) - np.roll(value, 1, axis=1)
    d -= (d * value).sum(-1, keepdims=True) * value
    missing = np.linalg.norm(d, axis=-1) < 1e-12
    return np.where(missing[..., None], complement(value)[..., 0, :], unit(d))


def probes(axes, value, steps, mode):
    n = value.shape[1]
    k, idx, h, side = np.indices((4, n, 4, 2)).reshape(4, -1)
    first = 3 * complement(value)[k, idx, h] * np.where(side[:, None], -1, 1)
    types = np.broadcast_to(k[:, None], (len(k), steps)).copy()
    pulses = np.broadcast_to(first[:, None, :], (len(k), steps, 5)).copy()
    gain = steps
    if mode == "stretch" and steps > 1:
        partner = np.array([np.flatnonzero(axes != a)[0] for a in axes])
        directions = tangent(value)
        prev, gain = 0, 1
        for t in range(1, steps):
            if t % 2:
                types[:, t] = partner[k]
                pulses[:, t] = 3 * directions[partner[k], 0]
            else:
                pulses[:, t] = 3 * directions[k, idx]
            prev, gain = gain, 3 * gain + prev
    query = 1 - axes[types[:, -1]]
    return experiments(types, grid(k, idx, axes, n), pulses, query), gain


def refine(ask, axes, value, steps, mode, total, rng):
    x, gain = probes(axes, value, steps, mode)
    require(total % 2 == 0, "Use complete pairs")
    repetitions = counts(len(x) // 2, total // 2, rng)
    signal = ask(x, np.repeat(repetitions, 2)).reshape(*value.shape[:2], 4, 2)
    coord = (signal[..., 0] - signal[..., 1]) / (2 * np.sqrt(2) * 3 * gain)
    change = np.einsum("...k,...kd->...d", coord, complement(value))
    change /= np.maximum(1, 2 * np.linalg.norm(change, axis=2, keepdims=True))
    return np.sqrt(1 - (change**2).sum(2, keepdims=True)) * value + change


def estimate(ask, seed, n, budget, cap, policy):
    require(
        n >= 4 and cap >= 0 and policy in ("stretch", "repeat", "single", "base"), "Invalid design"
    )
    require((cap == 0) == (policy == "base"), "Use a positive cap for refinements")
    rng = np.random.default_rng([62501, seed, n, budget])
    axes = wiring(ask)
    rest = budget - 320
    share = 2 * (3 * rest // (8 * max(1, cap))) if cap else 0
    value = initial(ask, axes, n, rest - share * cap, rng)
    history = [value]
    for t in range(1, cap + 1):
        value = refine(ask, axes, value, 1 if policy == "single" else t, policy, share, rng)
        history.append(value)
    return axes, np.stack(history)


def interpolate(value, k, z, derivative=False):
    """Periodic cubic Hermite interpolation with centered slopes, normalized to unit length."""
    n = value.shape[1]
    scale = n / (2 * np.arccos(z.dtype.type(-1)))
    u = z * scale
    j = np.floor(u).astype(int)
    t = (u - j)[:, None]
    a, b, c, d = (value[k, (j + i) % n] for i in (-1, 0, 1, 2))
    v1 = 0.5 * (c - a)
    v2 = a - 2.5 * b + 2 * c - 0.5 * d
    v3 = 0.5 * (d - a) + 1.5 * (b - c)
    raw = b + t * (v1 + t * (v2 + t * v3))
    v = unit(raw)
    if not derivative:
        return v
    dv = scale * (v1 + t * (2 * v2 + 3 * t * v3))
    return (dv - (dv * v).sum(1, keepdims=True) * v) / np.maximum(
        np.linalg.norm(raw, axis=1, keepdims=True), 1e-15
    )


def forecast(x, axes, value, lengths, dtype=np.float64):
    require(max(lengths) <= x.shape[1] and min(lengths) > 0, "Prediction outside word")
    z = x[:, 0, :2].astype(dtype)
    j = x[:, -1, 11:13].argmax(1)
    phi = x[:, -1, 13].astype(dtype)
    rows = np.arange(len(z))
    table = value.astype(dtype)
    for t, cmd in enumerate(x.transpose(1, 0, 2), 1):
        k = cmd[:, 2:6].argmax(-1)
        i = axes[k]
        velocity = interpolate(table, k, z[rows, i])
        z[rows, 1 - i] += cmd[:, 14] * (cmd[:, 6:11] * velocity).sum(1)
        if t in lengths:
            yield t, np.sqrt(dtype(2)) * np.cos(z[rows, j] + phi)
