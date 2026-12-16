"""Copy an inferred velocity into the trained architecture and propagate uncertain speeds."""

import numpy as np
import torch

from harness.storage import require
from readouts.models import Motion


@torch.no_grad()
def insert(task, theta, alpha, mode, dtype):
    require(theta.shape == (2, 6) and alpha.shape == (6,), "Wrong calibration")
    net = Motion(task, 32, mode).to(dtype=dtype).eval()
    net.speed.copy_(torch.tensor(theta[:, :2]) - net.base)
    signed = theta[:, 2:].reshape(2, 2, 2) * np.array([1, -1])[:, None, None]
    net.coef.copy_(torch.tensor(signed[:, : net.coef.shape[1]]))
    net.sensor.copy_(torch.tensor(alpha.reshape(3, 2) / 2))
    return net


def rule(order):
    q, w = np.polynomial.legendre.leggauss(order)
    speeds = 1 + 0.1 * q
    return np.r_[speeds, -speeds], np.tile(w / 4, 2)


def paths(inputs, theta, alpha, speeds=None):
    """When speeds is None, enumerate a fresh equiprobable sign at each A token."""
    a = inputs[..., 2] == 0
    depth = a.sum(1).max()
    require(depth <= 12 and np.isin(inputs[..., 2], [0, 1]).all(), "Invalid enumeration")
    width = 2**depth if speeds is None else len(speeds)
    index = np.arange(width)
    level = np.zeros((len(a), 1), int)
    x, y = [np.broadcast_to(inputs[:, 0, j : j + 1], (len(a), width)).astype(float) for j in (0, 1)]
    for mask, t in zip(a.T, inputs[..., 4].T, strict=True):
        t = t[:, None].astype(float)
        if mask.any():
            v = speeds
            if v is None:
                v = 1 - 2 * ((index >> level[mask]) & 1)
                level[mask] += 1
            x[mask] += theta[0, 0] * t[mask]
            y[mask] += v * t[mask]
        if (~mask).any():
            u = t[~mask]
            d = u * theta[1, 1]
            mid = y[~mask] + d / 2
            x[~mask] += theta[1, 0] * u
            for k, (c, s) in enumerate(theta[1, 2:].reshape(2, 2), 1):
                phi = 2 * np.pi * k * mid
                x[~mask] -= u * np.sinc(k * d) * (c * np.cos(phi) + s * np.sin(phi))
            y[~mask] += d
    if speeds is None:
        np.testing.assert_array_equal(level[:, 0], a.sum(1))
    phi = 2 * np.pi * x
    return alpha[0] * np.cos(phi) + alpha[1] * np.sin(phi)


def forecasts(inputs, theta, alpha):
    point = paths(inputs, theta, alpha, np.array([0.0, 1.0, -1.0]))
    fresh = paths(inputs, theta, alpha)
    out = dict(
        zero=point[:, 0],
        plus=point[:, 1],
        minus=point[:, 2],
        pair=point[:, 1:].mean(1),
        redraw=fresh.mean(1),
    )
    trace = dict(redrawn=fresh)
    for n in (8, 24):
        speeds, weights = rule(n)
        preds = paths(inputs, theta, alpha, speeds)
        trace[f"values_{n}"] = preds
        out[f"prior_{n}"] = preds @ weights
    return out, trace
