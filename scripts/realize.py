"""Realize a hidden linear recurrence from scalar pulse responses of length at most three."""

import itertools

import numpy as np
import torch

from aliasing import BASE, controls


def regression(x, y):
    """First input coefficient of each initial control word, with all other drives included."""
    u, mode, dt = x[:, :3].double().numpy().transpose(2, 0, 1)
    t = dt * (32 / BASE)
    if not np.isin(t, [31, 33]).all() or not np.isin(mode, [0, 1]).all():
        raise ValueError("Expected only the two observed durations and binary modes")
    code = (t - 31 + mode).astype(int)
    target = y[:, :3, 0].double().numpy()
    moments = []
    for length in (1, 2, 3):
        ids = np.ravel_multi_index(code[:, :length].T, (4,) * length)
        values = np.empty(4**length)
        for j in range(len(values)):
            rows = ids == j
            beta, _, rank, _ = np.linalg.lstsq(
                u[rows, :length], target[rows, length - 1], rcond=None
            )
            if rank != length:
                raise ValueError("Insufficient excitation")
            values[j] = beta[0]
        moments.append(values.reshape((4,) * length))
    return moments


def probes(warm):
    """Both signs use exactly the same history, modes, durations and subsequent controls."""
    words = torch.tensor(list(itertools.product(range(4), repeat=3)))
    if warm:
        u, m, d = controls(16, 196375)
        base = torch.stack((u, m, d * BASE), -1).float()
    else:
        base = torch.zeros(1, 3, 3)
    x = base[:, None, None].repeat(1, 2, len(words), 1, 1)
    x[:, :, :, -3:, 1] = words % 2
    x[:, :, :, -3:, 2] = (31 + 2 * (words // 2)) * (BASE / 32)
    x[:, 0, :, -3, 0] = 0.75
    x[:, 1, :, -3, 0] = -0.75
    return x.flatten(0, 2)


def moments(y):
    if y.shape not in ((128, 3, 1), (2048, 24, 1)) or not torch.isfinite(y).all():
        raise ValueError("Unexpected pulse responses")
    z = y[:, -3:, 0].double().numpy().reshape(-1, 2, 4, 4, 4, 3)
    diff = (z[:, 0] - z[:, 1]).mean(0) / 1.5
    return diff[..., 0].mean((1, 2)), diff[..., 1].mean(2), diff[..., 2]


def realize(response, rank=2):
    first, second, third = response
    h = np.vstack((first, second.T))
    shifted = np.concatenate([second.T[:, None, :], third.transpose(1, 2, 0)], axis=1)
    u, s, v = np.linalg.svd(h, full_matrices=False)
    if not 1 <= rank <= len(s) or s[rank - 1] <= s[0] * 1e-12:
        raise ValueError("Insufficient Hankel rank")
    root = np.sqrt(s[:rank])
    obs, reach = u[:, :rank] * root, root[:, None] * v[:rank]
    a = np.linalg.pinv(obs) @ shifted @ np.linalg.pinv(reach)
    w = np.tile(np.eye(rank + 1), (4, 1, 1))
    w[:, :rank, :rank] = a
    w[:, :rank, -1] = reach.T
    return torch.from_numpy(w.reshape(2, 2, rank + 1, rank + 1)), torch.from_numpy(obs[0]), s
