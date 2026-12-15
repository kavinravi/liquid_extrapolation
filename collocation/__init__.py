"""Fractional evaluation of a nonexpansive map. See notes/implicit.md."""

from functools import lru_cache
from math import ceil, isfinite, sqrt

import numpy as np


@lru_cache(maxsize=64)
def rule(t):
    """Rows interpolate stage inputs and final output from the start and mapped stages."""
    if not isfinite(t) or t <= 0 or t == int(t):
        raise ValueError("Expected a positive noninteger multiplier")
    m = ceil(t)
    i = np.arange(1, m, dtype=float)
    a = i * 0.5 * np.sqrt((t**2 - i**2) / (4 * i**2 - 1))
    x, u = np.linalg.eigh(np.diag(a, 1) + np.diag(a, -1))
    c = x + (t - 1) / 2
    b = t * u[0] ** 2
    nodes = np.r_[0.0, c + 1]
    targets = np.r_[c, t]
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        rows = np.stack(
            [
                np.prod((targets[:, None] - np.delete(nodes, j)) / (value - np.delete(nodes, j)), 1)
                for j, value in enumerate(nodes)
            ],
            1,
        )
    if (
        not (b > 0).all()
        or c[0] <= -1
        or c[-1] >= t
        or not np.allclose(rows.sum(1), 1.0, rtol=0, atol=1e-10)
    ):
        raise ArithmeticError("Insufficient precision for these nodes")
    for arr in (c, b, rows):
        arr.setflags(write=False)
    return c, b, rows


def solve(mapping, x, t, *, tolerance=1e-12, iterations=512):
    """Batch the stage axis first. Return the value, iterations and weighted stage-error bound.

    The bound assumes exact arithmetic and a nonexpansive mapping.
    """
    if (
        not isfinite(t)
        or t < 0
        or not isfinite(tolerance)
        or tolerance <= 0
        or type(iterations) is not int
        or iterations < 1
    ):
        raise ValueError("Invalid solve request")
    x = np.asarray(x, dtype=np.float64)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Need nonempty finite inputs")

    def apply(z):
        y = np.asarray(mapping(z))
        if y.shape != z.shape or not np.isfinite(y).all():
            raise ValueError("Wrong shape or nonfinite transition")
        return y

    if t == int(t):
        for _ in range(int(t)):
            x = apply(x[None])[0]
        return x, int(t), 0.0
    c, b, r = rule(float(t))
    m = len(c)
    scale = np.sqrt(b * (t - c))[:, None] / (1 - sqrt(m / (t + 1)))
    stages = np.broadcast_to(x, (m, *x.shape))
    for i in range(1, iterations + 1):
        data = np.concatenate((x[None], apply(stages)))
        out = np.tensordot(r, data, axes=1)
        bound = np.linalg.norm((out[:-1] - stages).reshape(m, -1) * scale)
        if bound <= tolerance:
            return out[-1], i, float(bound)
        stages = out[:-1]
    raise ArithmeticError(f"Stage solve exhausted {iterations} iterations, bound {bound:g}")
