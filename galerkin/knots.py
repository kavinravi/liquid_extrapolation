"""Continuous adaptive interpolation of absolute feedback at rate two and strength three."""

import numpy as np


def steps(commands):
    commands = np.asarray(commands, dtype=float)
    if (
        commands.ndim != 2
        or commands.shape[1] != 2
        or not np.isfinite(commands).all()
        or (abs(commands[:, 0]) > 1).any()
        or (commands[:, 1] < 0).any()
    ):
        raise ValueError("Expected bounded commands and finite nonnegative durations")
    dt = commands[:, 1]
    return np.stack([commands[:, 0], dt, np.exp(-2 * dt), -3 * np.expm1(-2 * dt)], 1)


def evolve(x, coeff, *, prefixes=False):
    """Return F and log(1/sqrt(F')). With one x per knot, also query its pre-step state."""
    z = np.asarray(x, dtype=float).copy()
    r = np.zeros_like(z)
    if prefixes:
        before = np.empty((len(coeff), 2))
    for j, (u, t, a, d) in enumerate(coeff):
        if prefixes:
            before[j] = z[j], r[j]
        e = z - u
        y = d * abs(e)
        z = u + a * e / (1 + y)
        r += t + np.log1p(y)
    if prefixes:
        return z, r, before
    return z, r


def knots(coeff):
    u = coeff[:, 0]
    lo = np.full_like(u, -1.0)
    hi = np.ones_like(u)
    for _ in range(55):
        mid = (lo + hi) / 2
        left = evolve(mid, coeff, prefixes=True)[2][:, 0] < u
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    x = (lo + hi) / 2
    _, r, before = evolve(x, coeff, prefixes=True)
    r0 = evolve(0.0, coeff)[1]
    jump = 2 * coeff[:, 3] * np.exp(r - r0 - 2 * before[:, 1])
    return x, jump


def summary(coeff, atoms, panels):
    if type(panels) is not int or panels < 1:
        raise ValueError("Use at least one panel")
    x, mass = atoms
    order = x.argsort()
    x, mass = x[order], mass[order]
    end = (1 + x) + mass.cumsum()
    times = np.r_[0, np.stack([end - mass, end], 1).ravel(), 2 + mass.sum()]
    positions = np.r_[-1, x.repeat(2), 1]
    times = np.maximum.accumulate(times)
    t, idx = np.unique(times, return_index=True)
    grid = np.interp(np.linspace(0, t[-1], panels + 1), t, positions[idx])
    grid[0], grid[-1] = -1.0, 1.0
    f, r = evolve(grid, coeff)
    return grid, f, np.exp(r - evolve(0.0, coeff)[1])


def evaluate(x, representation):
    grid, f, r = representation
    use = np.r_[True, np.diff(grid) > 0]
    return np.interp(x, grid[use], (f * r)[use]) / np.interp(x, grid[use], r[use])
