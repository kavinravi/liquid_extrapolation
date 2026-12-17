"""Uniform guarantees over arbitrary finite command histories using integer projections."""

from fractions import Fraction as F
from itertools import product, groupby
from latching.data import TESTS

import numpy as np
from harness.storage import require
from scripts.peak_intervals import GUARD, UNIT, M, sequences

EPS = UNIT // 64


def clamp(x, left, right):
    return min(right, max(left, x))


def step(z, p):
    return (clamp(z[0], p[0], p[1]), clamp(z[1], p[2], p[3]))


def validate(projections, m):
    require(len(projections) == 2 * m + 1, "Missing commands")
    for a, b, c, d in projections:
        require(0 <= a <= min(b, c) <= max(b, c) <= d <= UNIT, "Unordered projections")


def reachable(projections):
    validate(projections, M)
    # Endpoints can only be zero or a member of the finite list of clamp boundaries.
    states = [(0, 0)] + [None] * M
    while True:
        old = states.copy()
        for k, z in enumerate(old):
            if z is None:
                continue
            for j, p in enumerate(projections, -M):
                i = clamp(k, j, j + M)
                a, b = step(z, p)
                left, right = states[i] or (a, b)
                states[i] = min(left, a), max(right, b)
        if old == states:
            break
    require(states[0][0] == 0, "No initial state")
    for k, (left, right) in enumerate(states):
        require(0 <= left <= right <= UNIT, "Invalid reachable set")
        for j, p in enumerate(projections, -M):
            lo, hi = states[clamp(k, j, j + M)]
            a, b = step((left, right), p)
            require(lo <= a <= b <= hi, "Open invariant")
    return states


def error(intercept, weights, states, y, eps):
    lo, hi = (c * UNIT for c in intercept)
    for w, (a, b) in zip(weights, states, strict=True):
        corners = [x * z for x, z in product(w, [a - eps, b + eps])]
        lo += min(corners)
        hi += max(corners)
    return max(y - F(lo, UNIT * UNIT), F(hi, UNIT * UNIT) - y)


def uniform(panel, n):
    require(
        panel.dtype == np.int64
        and panel.shape == (9, 3 + 4 * (2 * M + 1))
        and n in (1, 4, 8)
        and not panel[0, 2:].any()
        and not panel[n + 1 :].any(),
        "Invalid peak panel",
    )
    intercept, *weights = panel[: 1 + n, :2].tolist()
    require(all(0 <= b - a <= 2 for a, b in [intercept, *weights]), "Loose readout")
    dev = panel[1 : n + 1, 2].tolist()
    require(all(0 <= x <= UNIT for x in dev), "Missing continuous bound")
    grid = []
    for p in panel[1 : n + 1, 3:].reshape(n, -1, 4).tolist():
        boxes = reachable(p)
        for _ in range(GUARD):
            boxes = [step(box, p[M]) for box in boxes]
        grid.append(boxes)
    # Between these kinks each signed error at each box vertex is affine in y.
    points = {0, UNIT, *dev, *(UNIT - x for x in dev)}
    result = {}
    for eps, label in ((0, "clean"), (EPS, "robust")):
        result["grid_" + label] = max(
            error(intercept, weights, z, F(k, M), eps)
            for k, z in enumerate(zip(*grid, strict=True))
        )
        result["continuous_" + label] = max(
            error(
                intercept,
                weights,
                [(max(0, y - d), min(UNIT, y + d)) for d in dev],
                F(y, UNIT),
                eps,
            )
            for y in points
        )
    return result


def finite(panel, n, split):
    """Enclose each prescribed pulse pair separately, including readout uncertainty."""
    d, _, eps = TESTS[split]
    m = d + 1
    require(
        0 < n <= 8
        and panel.shape == (9, 3 + 4 * (2 * m + 1))
        and panel.dtype == np.int64
        and not panel[0, 2:].any()
        and not panel[n + 1 :].any(),
        "Invalid finite panel",
    )
    a, *w = panel[: n + 1, :2].tolist()
    strips = panel[1 : n + 1, 3:].reshape(n, -1, 4).tolist()
    for p in strips:
        validate(p, m)
    result = F(0)
    for word in sequences(split):
        k = 0
        states = [(0, 0)] * n
        # A repeated identical clamp is idempotent for each of the two bounds.
        for j, _ in groupby(word):
            k = clamp(k, j, j + m)
            states = [step(z, p[j + m]) for z, p in zip(states, strips, strict=True)]
        result = max(result, error(a, w, states, F(k, m), int(eps * UNIT)))
    return result
