"""Choose a schedule using forecast values, then bound its actual worst regret."""

from functools import cache

import numpy as np

from harness.storage import require
from scripts import return_orders as ref

N = ref.N
ALL = (1 << (2 * N)) - 1
ALT = int("01" * N, 2)
SCALE = 10**7
GRID = 10**6
ERROR = SCALE // 200


def integers(x, shape):
    x = np.asarray(x, dtype=float)
    require(
        x.shape == shape and np.isfinite(x).all() and np.max(abs(x)) < 1000,
        "Invalid response table",
    )
    return np.rint(x * SCALE).astype(np.int64)


def probe(readings):
    """010 left/right and 101 left/right. Result is in units of 1/(2*SCALE)."""
    y = integers(readings, (2, 2))
    return tuple(map(int, y[0] + y[1, ::-1]))


def candidates(readings):
    """Complement-symmetrized path rewards. The additive constant cancels."""
    q = integers(readings, (N + 1, N + 1, 2))
    d = q[:-1] - q[1:]
    # A one on the given path is a zero on its complement.
    p = np.arange(101, dtype=np.int64)
    scores = d[..., 0, None] * p + d[..., 1, None] * (100 - p)
    values = np.zeros((N + 1, 101), dtype=np.int64)
    paths = np.zeros_like(values)
    for i in range(N + 1):
        for j in range(N + 1):
            if not i + j:
                continue
            if i:
                value = values[j] + scores[i - 1, j]
                code = paths[j] * 2
            if j:
                alt = values[j - 1] + scores[j - 1, i, ::-1]
                bit = paths[j - 1] * 2 + 1
                if i:
                    code = np.where(value >= alt, code, bit)
                    value = np.maximum(value, alt)
                else:
                    value, code = alt, bit
            values[j], paths[j] = value, code
    words = np.unique(np.r_[paths[-1], ALL - paths[-1], ALT, ALL - ALT])
    actions = words[:, None] >> np.arange(2 * N - 1, -1, -1) & 1
    count = actions.cumsum(1) - actions
    other = np.arange(2 * N) - count
    bit = actions.astype(bool)
    reward = np.zeros((len(words), 2), dtype=np.int64)
    for side in (0, 1):
        # Append a zero to a prefix with i zeros and j ones.
        select = bit if side else ~bit
        row, _ = np.where(select)
        i, j = (count, other) if side else (other, count)
        edge = d[i[select], j[select]]
        np.add.at(reward, row, edge[:, ::-1] if side else edge)
    require((actions.sum(1) == N).all(), "Unexpected quotas")
    return words, reward


def policy(actions, calibration):
    """Robust deterministic decision for each of the 51 possible report bins."""
    words, values = actions
    gap = abs(calibration[0] - calibration[1])
    den = max(1, 100 * gap)
    k = np.arange(51, dtype=np.int64)
    lo = np.maximum(0, (2 * k - 1) * gap - 200 * ERROR)
    hi = np.minimum(den, (2 * k + 1) * gap + 200 * ERROR)
    if 2 * den * int(np.max(abs(values))) >= 2**63:
        values = values.astype(object)

    def regret(p):
        score = p[:, None] * values[:, 0] + (den - p[:, None]) * values[:, 1]
        return score.max(1, keepdims=True) - score

    cost = np.maximum(regret(lo), regret(hi))
    return words[cost.argmin(1)]


def choose(reading, calibration, orders):
    """The deployed rule. Ties use the higher index."""
    from fractions import Fraction

    a, b = calibration
    if a == b:
        return int(orders[25])
    z = (2 * SCALE * Fraction(reading) - b) / (a - b)
    return int(orders[min(50, max(0, int(50 * z + Fraction(1, 2))))])


@cache
def reference():
    """True enclosures for testing a fixed policy. Never inputs to model selection."""
    left, right, _ = ref.contrast()
    tables = [ref.table(panel) for panel in (ref.LEFT, ref.RIGHT)]
    q = np.array(
        [[[t[i, j] for j in ref.RANGE] for i in ref.RANGE] for t in tables],
        dtype=np.int64,
    )
    d = q[:, :-1] - q[:, 1:, :, ::-1]
    # With integer weights the total scale is 1e18, including both roundings.
    require(
        2 * GRID * (int(np.max(abs(q))) + N * int(np.max(abs(d)))) < 2**63,
        "Policy bound overflow",
    )
    require(
        ref.SCALE % (200 * SCALE) == 0 and left[0] > right[1], "Unexpected calibration"
    )
    return np.array(left), np.array(right), q[:, N, N], d


def rounded_reference():
    left, right, _, _ = reference()
    y = np.array([left.sum(), right.sum()]) / (2 * ref.SCALE)
    return np.stack([y, y[::-1]])


def intervals(calibration, inner):
    """Closed outer and strictly attainable inner bounds at a millionth in p."""
    left, right, _, _ = reference()
    a, b = calibration
    sign = 1 if a >= b else -1
    if a == b:
        return np.zeros(51, dtype=np.int64), np.full(51, GRID, dtype=np.int64)
    center = 100 * b + 2 * np.arange(51, dtype=np.int64) * (a - b)
    radius = abs(a - b) + 200 * ERROR
    scale = ref.SCALE // (200 * SCALE)

    def limit(side, part):
        r = int(right[part])
        diff = int(left[part]) - r
        # Clip before multiplication to keep predictions far outside the physical
        # range from overflowing. Both exterior sentinels exclude the entire bin.
        t = ((center + side * radius) * scale - r).clip(-diff, 2 * diff)
        return t * GRID, diff

    v, d = limit(-1, int(not inner))
    w, e = limit(1, int(inner))
    lower = v // d + int(inner)
    upper = -((-w) // e) - int(inner)
    lower[0 if sign == 1 else -1] = 0
    upper[-1 if sign == 1 else 0] = GRID
    return np.maximum(0, lower), np.minimum(GRID, upper)


def worst(p, word):
    """Integer bounds at each p against all balanced schedules, two sides in parallel."""
    _, _, base, d = reference()

    def mix(pair):
        return p[:, None] * pair[0] + (GRID - p[:, None]) * pair[1]

    start = mix(base)
    # The same p applies at every vertex of the path.
    edge = p[:, None, None, None] * d[0] + (GRID - p[:, None, None, None]) * d[1]
    values = np.broadcast_to(start, (N + 1, len(p), 2)).copy()
    for i in range(N):
        values[0] += edge[:, i, 0]
        for j in range(1, N + 1):
            values[j] = np.maximum(values[j] + edge[:, i, j], values[j - 1])
    bits = word[:, None] >> np.arange(2 * N - 1, -1, -1) & 1
    require((bits.sum(1) == N).all(), "Unbalanced policy")
    rows, columns = np.where(bits == 0)
    zero = np.tile(np.arange(N), len(p))
    chosen = start + edge[rows, zero, columns - zero].reshape(len(p), N, 2).sum(axis=1)
    return np.maximum(values[-1] - chosen[:, ::-1], 0)


def certificate(calibration, orders):
    """Return a feasible loss and an upper bound, both in 1/(GRID*ref.SCALE)."""
    require(
        len(orders) == 51
        and all(0 <= int(w) <= ALL and int(w).bit_count() == N for w in orders),
        "Invalid policy",
    )
    if calibration[0] == calibration[1]:
        require(
            (np.array(orders) == orders[25]).all(),
            "Decision with zero contrast must be constant",
        )
    out = {}
    for inner, key in ((True, "lower"), (False, "upper")):
        lo, hi = intervals(calibration, inner)
        indices = np.flatnonzero(lo <= hi)
        require(indices.size > 0, "No feasible reports")
        bins = np.tile(indices, 2)
        p = np.r_[lo[indices], hi[indices]]
        scores = worst(p, np.asarray(orders, dtype=np.int64)[bins])[:, int(not inner)]
        index = scores.argmax()
        out[key] = int(scores[index])
        out[key + "_bin"] = int(bins[index])
        out[key + "_p"] = int(p[index])
    require(out["lower"] <= out["upper"], "Inconsistent bounds")
    return out
