"""Interpolate within a held voltage, using signed output probes and no future controls."""

import numpy as np
import torch

from scripts.drive_refs import predict

FRACTIONS = np.arange(1, 5) / 5
NODES = {"linear": (0, 1), "quadratic": (0, 1, 2), "cubic": (0, 1, 2, 3), "centered": (-1, 0, 1, 2)}


def branch(values, held):
    if held.shape != (*values.shape, 3):
        raise ValueError("Wrong held predictions")
    np.testing.assert_allclose(values, held[..., 0], rtol=1e-5, atol=2e-6)
    past = np.pad(values, ((0, 0), (2, 0)))
    return np.concatenate(
        (past[:, :-2, None], past[:, 1:-1, None], values[..., None], held[..., 1:]), axis=2
    )


def schedules(n):
    start = np.arange(n)[:, None]
    return np.minimum(start, np.arange(n + 2)), start + np.arange(3)


@torch.no_grad()
def neural(net, x):
    if net.training:
        raise ValueError("Expected evaluation mode")
    b, t, d = x.shape
    idx, take = schedules(t)
    values = net.signed(x).squeeze(-1).double().numpy()
    expanded = x[:, idx].reshape(b * t, t + 2, d)
    y = net.signed(expanded).reshape(b, t, t + 2).double().numpy()
    return branch(values, y[:, np.arange(t)[:, None], take])


def classical(name, params, u):
    n = u.shape[1]
    idx, take = schedules(n)
    values = predict(name, params, u)
    y = predict(name, params, u[:, idx].reshape(-1, n + 2)).reshape(len(u), n, n + 2)
    return branch(values, y[:, np.arange(n)[:, None], take])


def basis(nodes, t):
    return np.stack([np.prod([(t - j) / (i - j) for j in nodes if j != i], axis=0) for i in nodes])


def dense(z, magnitude):
    def sensor(v):
        return np.abs(v) if magnitude else v

    out = {}
    for endpoint, j in [("left", 1), ("right", 2)]:
        out[endpoint] = np.repeat(sensor(z[..., j, None]), 4, axis=-1)
    for name, nodes in NODES.items():
        weights = basis(nodes, FRACTIONS)
        vals = z[..., np.array(nodes) + 1]
        out["signed_" + name] = sensor(vals @ weights)
        out["measured_" + name] = sensor(vals) @ weights
    return out
