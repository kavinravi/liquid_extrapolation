"""Exact material overlap and probes for notes/volume.md."""

import numpy as np


def kernel(dt, speed):
    """One tracer transfer matrix per pressure schedule."""
    if dt.shape != speed.shape or not all(
        np.isfinite(v).all() and (v > 0).all() for v in (dt, speed)
    ):
        raise ValueError("Expected finite positive durations and speeds")
    end = (dt.astype(np.float64) * speed).cumsum(1)
    begin = np.pad(end[:, :-1], ((0, 0), (1, 0)))
    hi = np.minimum(end[:, :, None] - 1, end[:, None, :])
    lo = np.maximum(begin[:, :, None] - 1, begin[:, None, :])
    return np.maximum(hi - lo, 0) / dt[:, :, None]


def cube(error):
    """Expectation over fair signs, uniform error and an attaining witness per schedule."""
    mse = np.square(error).sum((1, 2)) / error.shape[1]
    i = np.arange(len(error))
    rows = np.abs(error).sum(2)
    j = rows.argmax(1)
    witness = np.where(error[i, j] < 0, -1, 1).astype(np.int8)
    return mse, rows[i, j], j, witness


def probes():
    order = [[(0, 1, 0.25), (a, 0, 0.375), (-a, 0, 0.375), (0, 0, 1 / 64)] for a in (1, -1)]
    rank = [
        [(0, 1, 2), (a * u, 1, 1), (0, 1, t)]
        for a in (1, -1)
        for u in (0.5, 1)
        for t in (0.05, 0.6)
    ]
    return np.array(order), np.array(rank)


def rank_bound(last):
    pos, neg = np.asarray(last).reshape(2, 2, 2)
    return min(0.5, np.linalg.svd((pos - neg) * 0.5, compute_uv=False)[1] * 0.5)
