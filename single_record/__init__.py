"""Active fixed-cadence identification using only a callback for the next mean flux."""

from math import ceil, exp, expm1, log, sqrt

import numpy as np
from scipy.optimize import brentq

from graded import amplitudes
from pulses import enforce, identify
from pulses.systems import H

LOW, HIGH = 1.0, 80.0
GAIN = (0.2, 0.9)


def design(panels, epsilon, method):
    if method not in ("hold", "coarse", "wash", "half") or not (0 <= epsilon < 1):
        raise ValueError("Invalid record design")
    grid = amplitudes(panels)
    error = max((4 * panels) ** -3, epsilon)
    k = ceil(-log(error) / (H * LOW))
    m = max(2, ceil(panels**0.75)) if method in ("hold", "coarse") else 0
    long = np.abs(grid) == 1
    counts = np.full(len(grid), k)
    if m:
        counts[~long] = np.ceil(np.log(2 / (1 - np.abs(grid[~long]))) / (H * LOW))
    elif method == "half":
        counts[~long] = ceil(k / 2)
    cost = ceil(1 / H) + k + 1 + counts.sum() + 2 * len(grid)
    if method != "wash":
        cost += k + 1 + (~long).sum()
    if m:
        cost += (2 * m + 1) * (k + 2)
    return grid, sqrt(error), k, m, counts, int(cost)


def calibrate(read, panels, epsilon, method="hold"):
    grid, small, k, m, counts, cost = design(panels, epsilon, method)
    n = 0

    def hold(u, count=1):
        nonlocal n
        if not -1 <= u <= 1:
            raise ValueError("Invalid drive")
        for _ in range(count):
            y = read(float(u))
            if not np.isfinite(y):
                raise ValueError("Invalid measurement")
            n += 1
        return y

    hold(0, ceil(1 / H))
    gain = float(np.clip(hold(1, k + 1) - 1, *GAIN))
    trace = dict(gain=gain, grid=grid)
    if method != "wash":
        hold(0, k)

        def slope(x):
            return -expm1(-x) / x

        estimate = 1 - (hold(small) - 1) / (gain * small)
        a = float(np.clip(estimate, slope(H * HIGH), slope(H * LOW)))
        s = brentq(lambda x: slope(x) - a, H * LOW, H * HIGH)
        ratio = exp(-s) / a
        trace.update(slope=a, ratio=ratio)
    if m:
        table = []
        for u in np.linspace(-1, 1, 2 * m + 1):
            hold(0, k)
            table.append((hold(u), hold(0)))
        x, _, f, q = identify(np.array(table), H, gain, LOW, HIGH)
        q = enforce(x, q, -expm1(-H * LOW))
        trace.update(coarse=table, coarse_f=f, coarse_q=q)

    measured, starts, offsets = [], [], []
    for r, count in zip(grid, counts, strict=True):
        mean = (hold(0, count) - 1) / gain
        guess = origin = 0.0
        room = 1 - abs(r)
        if room and method != "wash":
            if m:
                residual = np.interp(-mean, f, x)
                guess = np.interp(residual, x, q) - residual
                guess = np.clip(guess, -room, room)
            mean = (hold(guess) - 1) / gain
            origin = guess if method == "coarse" else guess + ratio * (mean - guess)
            origin = np.clip(origin, -room, room)
        offsets.append([guess, origin])
        starts.append(n)
        measured.append([hold(r + origin) - gain * origin, hold(origin) - gain * origin])
    if n != cost:
        raise ArithmeticError("Record length changed")
    trace.update(pairs=measured, offsets=offsets, starts=starts)
    return trace
