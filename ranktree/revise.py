"""Terminal recalibration from paired order comparisons. One record per row, time last."""

from bisect import bisect_left, insort
from functools import lru_cache

import numpy as np

from .batch import predict

CUTS = (1.25, 1.75, 2.5)
NAMES = (
    "whole",
    "one",
    "forward",
    "split125",
    "split175",
    "split250",
    "symmetric",
    "radius32",
    "radius512",
)


@lru_cache(maxsize=96)
def design(n):
    sizes = 2 ** np.arange((n - 1).bit_length())
    grid = np.unique(np.r_[sizes, n - sizes])
    time = np.arange(1, n)
    return grid, time, np.sqrt(n * time * (n - time).astype(float))


def split(x):
    """Find a threshold on a dyadic grid, then optimize the split time for that threshold."""
    n = len(x)
    if n < 2:
        raise ValueError("Split requires two or more readings")
    grid, t, den = design(n)
    order = np.argsort(x)
    # Only the ranks in the smaller group and their immediate predecessors can be extrema.
    if n >= 1024:
        rank = np.empty_like(order)
        rank[order] = np.arange(1, n + 1)
        best = -1.0
        for k in grid:
            m = min(k, n - k)
            r = np.sort(rank[:k] if k == m else rank[k:])
            after = n * t[:m] - m * r
            j = after.argmax()
            high = after[j]
            low = n - m - after.min()
            a = max(high, low) / den[k - 1]
            if a > best:
                best = a
                count = r[j] if high >= low else r[after.argmin()] - 1
    else:
        count_left = (order[None, :-1] < grid[:, None]).cumsum(axis=1)
        value = np.abs(n * count_left - grid[:, None] * t) / den[grid - 1, None]
        count = value.argmax() % (n - 1) + 1
    prefix = (x[:-1] <= x[order[count - 1]]).cumsum()
    values = np.abs(n * prefix - t * count) / den
    j = values.argmax()
    return int(j + 1), float(values[j])


def ranks(x):
    order = np.argsort(x)
    y = np.empty(len(x))
    y[order] = 2 * np.arange(1, len(x) + 1) / (len(x) + 1) - 1
    return y


def segments(x):
    """Return whole-list, one-cut, and three recursive rank estimates."""
    n = len(x)
    result = np.empty((2 + len(CUTS), n))
    result[0] = ranks(x)
    result[1:] = result[0]
    if n > 1:
        limit = 2 * (n - 1).bit_length()
        stack = [(0, n, len(CUTS), 0)]
        while stack:
            left, right, active, depth = stack.pop()
            where, stat = split(x[left:right])
            stop = min(active, bisect_left(CUTS, stat))
            if stop == 0 and depth:
                continue
            pivot = left + where
            for a, b in ((left, pivot), (pivot, right)):
                current = ranks(x[a:b])
                if depth == 0:
                    result[1, a:b] = current
                result[2 : 2 + stop, a:b] = current
                if stop and b - a >= 7 and depth + 1 < limit:
                    stack.append((a, b, stop, depth + 1))
    return result


def window(x, radius):
    v = x.tolist()
    out = np.empty(len(v))
    ref = sorted(v[:radius])
    for i, t in enumerate(v):
        if i > radius:
            ref.pop(bisect_left(ref, v[i - radius - 1]))
        if i + radius < len(v):
            insort(ref, v[i + radius])
        out[i] = 2 * (bisect_left(ref, t) + 1) / (len(ref) + 1) - 1
    return out


def candidates(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty matrix of finite records")
    if not np.all(np.diff(np.sort(x, axis=1), axis=1) > 0):
        raise ValueError("Tied readings")
    forecasts = np.empty((len(NAMES), *x.shape))
    for i, row in enumerate(x):
        estimates = segments(row)
        forecasts[:2, i] = estimates[:2]
        forecasts[3:6, i] = estimates[2:]
        forecasts[7, i] = window(row, 32)
        forecasts[8, i] = window(row, 512)
    forecasts[2] = predict(x, likelihood=True)
    forecasts[6] = (forecasts[2] + predict(x[:, ::-1], likelihood=True)[:, ::-1]) / 2
    return forecasts


def select(x, swaps):
    """Return all reconstructed inputs and per-half validation losses for an even horizon."""
    x = np.asarray(x, dtype=float)
    if (
        x.ndim != 2
        or x.shape[-1] % 2
        or swaps.shape != (len(x), x.shape[-1] // 2)
        or swaps.dtype != bool
    ):
        raise ValueError("Expected a Boolean assignment per adjacent pair")
    b, n = x.shape
    loc = 2 * np.arange(n // 2) + swaps
    index = np.stack((loc, loc + 1 - 2 * swaps), axis=1)
    half = x[np.arange(b)[:, None, None], index]
    pred = candidates(half.reshape(2 * b, -1)).reshape(len(NAMES), b, 2, -1)
    target = half[:, ::-1] <= half
    losses = (((pred + 1) / 2 - target) ** 2).mean(-1)
    restored = np.empty((len(NAMES), b, n))
    np.put_along_axis(
        restored, index[None].reshape(1, b, n), pred.reshape(len(NAMES), b, n), axis=-1
    )
    return restored, losses


def chosen(pred, losses, swaps, limit=len(NAMES)):
    decision = losses[:limit].argmin(0)
    ids = np.where(swaps, decision[:, 1, None], decision[:, 0, None])
    ids = np.stack((ids, decision.sum(1)[:, None] - ids), -1).reshape(pred.shape[1:])
    return np.take_along_axis(pred, ids[None], axis=0)[0], decision


def refit(full, decision):
    rows = np.arange(full.shape[1])
    return (full[decision[:, 0], rows] + full[decision[:, 1], rows]) / 2
