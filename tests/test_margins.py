from itertools import product

import numpy as np

from scripts import margins_test as panel


def test_single_channel_rank_and_sign():
    d, rows = panel.compare(27, 16, 8)
    assert len(rows) == 18
    for k in range(len(panel.BIAS)):
        for m in (1, 4, 16):
            x = d[f"x{k}"].reshape(-1, m, 8)
            rank = (x[:, None] < x[:, :, None]).sum(2).reshape(16, 8)
            np.testing.assert_array_equal(d[f"rank{k}_{m}"], rank)
        np.testing.assert_array_equal(d[f"out{k}_1"], 0)
    np.testing.assert_array_equal(d["s5"], 1)
    # Brute-force the ideal sign posterior on a short history.
    p = np.array(list(product((-1, 1), repeat=5)))
    a = np.exp(-panel.RATE / 16)
    prior = np.prod(1 + a * p[:, 1:] * p[:, :-1], axis=1)
    inc = 1.5 * np.sqrt(3 / 16) * d["y"][:5]
    mass = prior[:, None] * np.exp(p @ inc)
    np.testing.assert_allclose(panel.terminal(inc, 16), p[:, -1] @ mass / mass.sum(0), atol=1e-14)


def test_tangential_test_function():
    # Q = (1-u²) psi_u, psi = cos(pi u) v. An odd w would cancel this symmetric integral.
    u, w = np.polynomial.legendre.leggauss(48)
    u, v = np.meshgrid(u, u)
    p = np.outer(w, w) / 4
    a, da, dda = np.cos(np.pi * u), -np.pi * np.sin(np.pi * u), -(np.pi**2) * np.cos(np.pi * u)
    psi = a * v
    f = 1 - u * u
    q = f * da * v
    bracket = (-2 * u * da + f * dda) * v * a - f * da * da * v
    phi = (1 - u * u) ** 2 * (1 - v * v) ** 2 * v
    du = -4 * u * (1 - u * u) * (1 - v * v) ** 2 * v
    dv = (1 - u * u) ** 2 * (1 - v * v) * (1 - 5 * v * v)
    tau = da * v * dv - a * du
    h = 1 - np.tanh(0.6 * psi + 0.2) ** 2
    assert abs(np.sum(p * h * tau)) < 1e-13
    left = np.sum(p * h * q * tau)
    assert abs(left) > 1e-4
    np.testing.assert_allclose(left, np.sum(p * h * phi * bracket), atol=1e-13)
