from itertools import product

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from galerkin import encode, generator, transition


def test_linear_exact_at_one_mode():
    x = np.linspace(-1, 1, 41)
    state = encode(x, 1)
    for u, t in [(0.0, 0.1), (-1.0, 2.0), (0.97, 1e-6), (0.3, 0.0), (1.0, 1 / 32)]:
        prev = x
        a = np.exp(-2 * t)
        x = u + (prev - u) * a
        y = u * t + (prev - u) * (-np.expm1(-2 * t)) / 2
        state = state @ transition(generator(u, 1), t)[:-1, :]
        np.testing.assert_allclose(state[:, 1], x, atol=3e-14, rtol=0)
        np.testing.assert_allclose(state[:, -1], y, atol=3e-14, rtol=0)
        state = state[:, :-1]


def test_instantaneous_generator_and_energy():
    x = np.linspace(-1, 1, 157)
    for u, m, alpha in product([-1.0, 0.0, 0.421, 1.0], [3, 4, 9, 18], [0.0, 6.0]):
        g = generator(u, m, cubic=6, absolute=alpha)
        if alpha == 0:
            np.testing.assert_allclose(
                encode(x, m) @ g[:, 1], 2 * (u - x) + 6 * (u - x) ** 3, rtol=0, atol=1e-11
            )
        assert np.linalg.eigvalsh((g + g.T)[1:, 1:] / 2).max() <= -1 + 1e-11


def test_product_emits_endpoint_and_integral():
    m = 32
    x = np.array([0.0, -1.0, 0.4, 1.0])
    f = np.eye(m + 2)
    z = x.copy()
    area = np.zeros_like(z)
    for u, t in [(0.51, 0.25), (-0.8, 1 / 16), (0.0, 0.25), (0.1, 0.375)]:

        def rhs(_, state):
            a = state[: len(z)]
            return np.r_[2 * (u - a) + 6 * (u - a) ** 3, a]

        sol = solve_ivp(rhs, (0, t), np.r_[z, area], method="DOP853", atol=2e-14, rtol=2e-13)
        assert sol.success
        z, area = np.split(sol.y[:, -1], 2)
        g = generator(u, m, cubic=6.0)
        step = transition(g, t)
        half = transition(g, t / 2)
        np.testing.assert_allclose(step, half @ half, atol=1e-13, rtol=1e-11)
        f = f @ step
        est = encode(x, m) @ f[:-1, :]
        np.testing.assert_allclose(est[:, 1], z, rtol=0, atol=1e-8)
        np.testing.assert_allclose(est[:, -1], area, rtol=0, atol=1e-8)


def test_boundary_at_high_order():
    for u in (-1, 0.1, 1):
        g = generator(u, 64)
        assert np.linalg.eigvalsh((g + g.T)[1:, 1:] / 2).max() < -1 + 1e-10


def test_reject_bad_lift():
    for u in (np.inf, -2, np.nan):
        with pytest.raises(ValueError):
            generator(u, 4)
    with pytest.raises(ValueError):
        encode([0, 1.1], 3)
    with pytest.raises(ValueError):
        transition(np.eye(2), -0.1)
