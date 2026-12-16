"""Evaluate exact RankTree predictions along the last axis in dyadic batches."""

import numpy as np

from . import LOG2


def previous(x, m):
    """Compare with the preceding non-overlapping block, using rank counts for each query."""
    z = x.reshape(len(x), -1, m)
    p = np.full_like(z, 0.5)
    if z.shape[1] == 1:
        return p.reshape(x.shape)
    ref, now = z[:, :-1], z[:, 1:]
    if m <= 16:
        count = np.sum(ref[..., None, :] < now[..., None], axis=-1)
    else:
        # Current queries precede reference samples in ties, for bisect_left.
        order = np.argsort(np.concatenate((now, ref), axis=-1), axis=-1, kind="stable")
        count = np.empty_like(order)
        np.put_along_axis(count, order, np.cumsum(order >= m, axis=-1), axis=-1)
        count = count[..., :m]
    p[:, 1:] = (count + 1) / (m + 2)
    return p.reshape(x.shape)


def predict(x, *, likelihood=False):
    """The next reading changes only later forecasts of the same parity."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 0 or x.shape[-1] < 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite, nonempty records")
    n = x.shape[-1]
    depth = (n - 1).bit_length()
    a = np.pad(x.reshape(-1, n), ((0, 0), (0, 2**depth - n)))
    z = np.zeros_like(a)
    z[:, :-1] = a[:, 1:] <= a[:, :-1]

    def log_weight(p):
        return np.log(np.where(z, p, 1 - p)) if likelihood else -0.5 * (z - p) ** 2

    pred = previous(a, 1)
    before = np.zeros_like(a)
    total = log_weight(pred)
    for level in range(1, depth + 1):
        m = 2**level
        leaf = previous(a, m)
        own = log_weight(leaf).reshape(-1, m // 2, 2).cumsum(axis=1)
        stop = np.zeros_like(own)
        stop[:, 1:] = own[:, :-1]
        split = before.reshape(stop.shape)
        if level > 1:
            pairs = total.reshape(-1, 2, 2)
            split[:, m // 4 :] += pairs[:, :1]
            total = pairs.sum(axis=1)
        total = np.logaddexp(own[:, -1], total.reshape(-1, 2)) - LOG2
        normalizer = np.logaddexp(stop, split)
        weight = np.exp(stop - normalizer).reshape(a.shape)
        pred += weight * (leaf - pred)
        before = (normalizer - LOG2).reshape(a.shape)
    return (2 * pred[:, :n] - 1).reshape(x.shape)
