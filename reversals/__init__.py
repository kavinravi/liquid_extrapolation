"""Inputs and interval measurements for the fixed-count rearrangement experiment."""

import numpy as np
from scipy.integrate import solve_ivp

from pulses.systems import C, H, LAWS, solve, truth

POLICIES = ("uniform", "one", "atoms", "hold", "reverse", "sparse")
FIELDS = {**LAWS, "edge": lambda r: 2 * r + 6 * np.maximum(0, r - 1.8) ** 2}


def arrange(u, policy, seed):
    if u.ndim != 2 or u.shape[1] != 24 or not np.all(np.abs(u) <= 1) or policy not in POLICIES:
        raise ValueError("Expected a named design and 24 bounded commands")
    x = u.copy()
    if policy == "one":
        x[0] = [-1] * 22 + [1, 0]
    elif policy == "atoms":
        flip = np.random.default_rng([1_870_000_000, seed]).random(u.shape) < 0.5
        x[flip] = np.where(u[flip] < 0, -1, 1)
    elif policy != "uniform":
        stride = 32 if policy == "sparse" else 2
        selected = x[::stride]
        order = selected[:, 0].argsort(kind="stable")
        cols = np.sort(selected[:, 1:23], axis=0)
        if policy != "hold":
            cols[:, -1] = cols[::-1, -1].copy()
        selected[order, 1:23] = cols
        np.testing.assert_array_equal(np.sort(x, axis=0), np.sort(u, axis=0))
        np.testing.assert_array_equal(x[:, [0, -1]], u[:, [0, -1]])
    return x


def observations(x, law):
    if law != "edge":
        return (truth(x, law) - 1).astype(np.float32)
    z = np.zeros(len(x))
    result = np.empty(x.shape[:2], np.float32)
    for i, (u, _, dt) in enumerate(x.astype(float).transpose(1, 2, 0)):
        if not np.all(dt == dt[0]):
            raise ValueError("Common intervals needed")
        r = u - z
        f = np.exp(-2 * dt)
        end, mean = r * f, (r * (1 - f) / 2) / dt
        hit = r > 1.8
        if hit.any():
            end[hit], mean[hit] = solve(r[hit], dt[0], FIELDS[law])
        z = u - end
        result[:, i] = (1 + C * (u - mean)) - 1
    return result


def labels(u, law):
    x = np.ones((*u.shape, 3))
    x[..., 0] = u
    x[..., 2] = H
    return observations(x, law)


def query(law, n):
    """Mean speed on a four-unit hold at -1 and equal divisions of the hold at +1."""
    field = FIELDS[law]
    residual, avg = solve(np.array([-1.0]), 4.0, field)

    def rhs(_, y):
        return [-field(y[0]), y[0]]

    sol = solve_ivp(
        rhs,
        (0, 4),
        [2 + residual[0], 0.0],
        t_eval=np.arange(4 * n + 1) / n,
        rtol=2e-13,
        atol=2e-15,
        method="DOP853",
        max_step=1 / 128,
    )
    if not sol.success:
        raise ArithmeticError(sol.message)
    return 1 + C * np.r_[-1 - avg[0], 1 - n * np.diff(sol.y[1])]
