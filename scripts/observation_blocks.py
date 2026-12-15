"""Known exogenous sensors. Compress interval evidence without consulting the measurements."""

import math

import numpy as np

from harness.storage import require


def bins(weights, count):
    """Isolate crossings and use spare blocks to refine the heaviest interval."""
    n = len(weights)
    if count >= n:
        return np.arange(n + 1)
    total = np.r_[0.0, np.cumsum(weights)]
    if total[-1] == 0:
        return np.arange(count + 1) * n // count
    marks = np.linspace(0, total[-1], (count + 1) // 2 + 1)[1:-1]
    ix = np.searchsorted(total, marks)
    cuts = np.unique(np.r_[0, ix, ix[total[ix] != marks] - 1, n])
    while len(cuts) <= count:
        mass = np.diff(total[cuts])
        k = np.argmax(np.where(np.diff(cuts) > 1, mass, -1.0))
        a, b = cuts[k : k + 2]
        mid = np.searchsorted(total, (total[a] + total[b]) / 2)
        cuts = np.insert(cuts, k + 1, max(a + 1, min(mid, b - 1)))
    return cuts


def recent(q, rate, blocks):
    """Group by signal energy from the end. Keep the most recent groups at small budgets."""
    signal = np.cumsum(q[::-1])
    keep = min(len(q), np.searchsorted(signal, 12 * math.log(2 * blocks)) + 1)
    starts, at = [], 0
    while at < keep and len(starts) < blocks:
        energy = signal[at - 1] if at else 0.0
        stop = min(keep, np.searchsorted(signal, energy + 4) + 1)
        starts.append((len(q) - stop, len(q) - at))
        at = stop
    sizes = np.array([b - a for a, b in starts])
    allocation = np.ones(len(sizes), dtype=int)
    left = min(blocks, at) - len(starts)
    priority = (np.arange(len(starts)) + 2.0) ** -2
    while left:
        score = priority * (allocation < sizes)
        share = left * score / score.sum()
        delta = np.minimum(sizes - allocation, share.astype(int))
        allocation += delta
        left -= delta.sum()
        order = np.argsort(-(share % 1), kind="stable")
        take = order[allocation[order] < sizes[order]][:left]
        allocation[take] += 1
        left -= len(take)
    cuts = []
    for (a, b), count in reversed(list(zip(starts, allocation, strict=True))):
        weight = np.zeros(b - a)
        for v in q[a:b], rate[a:b]:
            if v.sum() > 0:
                weight += v / v.sum()
        cuts.extend(a + bins(weight, count)[:-1])
    return np.array([*cuts, len(q)])


def schedule(b, rate, d, rule):
    b, rate = np.asarray(b, float), np.asarray(rate, float)
    require(b.ndim == 1 and len(b) > 0 and b.shape == rate.shape, "Bad signal shape")
    require(
        np.isfinite(b).all() and np.isfinite(rate).all() and np.all(rate >= 0),
        "Invalid rate or signal",
    )
    require(type(d) is int and d >= 2, "Expected at least two measurements")
    n = len(rate)
    count = min(n, d if rule == "end" else d // 2)
    if rule in ("recent", "omit"):
        cuts = recent(b * b, rate, count)
    elif rule == "duration":
        cuts = bins(rate, count)
    elif rule in ("equal", "end"):
        cuts = np.arange(count + 1) * n // count
    else:
        raise ValueError(rule)
    require(
        0 <= cuts[0] < n and cuts[-1] == n and np.all(np.diff(cuts) > 0) and len(cuts) <= count + 1,
        "Bad cuts",
    )
    starts = cuts[:-1]
    t = np.add.reduceat(rate, starts)
    left, right = np.zeros(n), np.zeros(n)
    if rule == "end":
        right[cuts[0] :] = b[cuts[0] :]
    else:
        for a, z, total in zip(starts, cuts[1:], t, strict=True):
            if total == 0 or z == a + 1:
                right[a:z] = b[a:z]
                continue
            s = np.minimum(np.cumsum(rate[a:z]), total)
            s[-1] = total
            # sinh(u)/sinh(total) in scaled form for large rates.
            denom = -np.expm1(-2 * total)
            left[a:z] = b[a:z] * np.exp(-s) * (-np.expm1(-2 * (total - s))) / denom
            right[a:z] = b[a:z] * np.exp(s - total) * (-np.expm1(-2 * s)) / denom
    cross = np.add.reduceat(left * right, starts)
    if rule == "omit":
        cross.fill(0)
    return dict(cuts=cuts, left=left, right=right, rate=t, cross=cross)


def transition(x, edge):
    """Half log odds after a symmetric transition with log off/diagonal ratio edge."""
    return (np.logaddexp(x, edge - x) - np.logaddexp(-x, edge + x)) / 2


def edges(rate):
    with np.errstate(divide="ignore"):
        return np.log(np.tanh(rate / 2))


def evaluate(x, plan):
    """First axis is time, second is independent records with the same exogenous schedule."""
    require(x.ndim == 2 and len(x) == len(plan["left"]), "Wrong readings")
    left, right = (
        np.add.reduceat(x * plan[name][:, None], plan["cuts"][:-1], axis=0)
        for name in ("left", "right")
    )
    path = np.empty_like(left)
    edge = edges(plan["rate"]) + 2 * plan["cross"]
    y = np.zeros(x.shape[1])
    for i in range(len(left)):
        y = path[i] = transition(y + left[i], edge[i]) + right[i]
    return dict(z_left=left, z_right=right, half_odds=path, out=np.tanh(y))
