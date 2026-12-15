from itertools import product

import numpy as np
import pytest

from scripts.offset import RATIOS, draws, score, predict, subtraction


def law(n, k):
    signs = np.array(list(product((-1, 1), repeat=n)))
    a = np.exp(-k / n)
    return signs, 0.5 * np.prod((1 + a * signs[:, :-1] * signs[:, 1:]) / 2, axis=1)


@pytest.mark.parametrize("k,g", [(1.0, 1.0), (2.0, np.sqrt(8))])
def test_projected_paths(k, g):
    n = 8
    bank = draws(n, 119, batch=16)
    d, rows = score(bank, k, g * g, 119)
    assert len(rows) == 15
    signs, p = law(n, k)
    shift = g / np.sqrt(n) * signs
    for i, w in enumerate(bank["w"].transpose(2, 0, 1)):
        for j, r in enumerate(RATIOS):
            z = d["y"] - w * d["shift"][:, j, i]
            norm = g * g - (shift @ w) ** 2 / (n * (1 + r))
            posterior = p[:, None] * np.exp(shift @ z - 0.5 * norm)
            ref = signs[:, -1] @ posterior / posterior.sum(0)
            np.testing.assert_allclose(d["projected_32"][:, j, i], ref, atol=2e-12, rtol=2e-12)
    direct = p[:, None] * np.exp(shift @ d["y"])
    np.testing.assert_allclose(d["ref"][:, 0, 0], signs[:, -1] @ direct / direct.sum(0), atol=2e-13)


def test_balanced_no_switch():
    n = 256
    bank = draws(n, 8)
    x = bank["noise"] + 1 / np.sqrt(n)
    w = bank["w"]
    val = predict(x, w, subtraction(x, w, bank["total"], 0.375), 0, 1)
    np.testing.assert_allclose(
        val[:, :, 2:] - np.tanh(x.sum(0)[:, None, None] / np.sqrt(n)), 0, atol=5e-13
    )
    with pytest.raises(ValueError):
        draws(31, 8)


def test_quadratic_moments_and_inverse():
    n, k, q = 7, 2, 3
    signs, p = law(n, k)
    w = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0])
    b = np.sqrt(q / n)
    a = np.exp(-k / n)
    rate = np.array([[1 + a, 1 - a], [1 - a, 1 + a]]) / 2
    D = np.diag(np.exp(b * b * np.array([1, -1, -1, 1])))
    A = np.kron(rate, rate) @ D
    eta = a * np.exp(b * b)
    d = a * np.exp(-b * b)
    pair = np.array([[1, 0, 0, 1], [0, 1, 1, 0]])
    reduced = (pair @ A)[:, :2]

    def mat(r):
        return np.linalg.matrix_power(A, r)

    c = np.array([(pair[0] @ mat(t))[1] for t in range(n + 1)])
    u = np.array(
        [
            sum(w[i - 1] * d ** (n - i) * c[i - stop] for i in range(stop + 1, n + 1))
            for stop in range(n + 2)
        ]
    )
    for stop in range(1, n):
        value = u[stop] - np.trace(reduced) * u[stop + 1] + np.linalg.det(reduced) * u[stop + 2]
        np.testing.assert_allclose(value, c[1] * w[stop] * d ** (n - stop - 1), atol=1e-12)
    # L^2 Cov(S,theta_n) as the expectation of the product of differences on two independent paths.
    kernel = 0.5 * np.outer(p, p) * np.exp(b * b * (signs @ signs.T))
    kernel *= signs[:, -1, None] - signs[None, :, -1]
    v = signs @ w
    kernel *= v[:, None] - v[None, :]
    coords = b * (signs[:, None, :] + signs[None, :, :])
    for j in range(1, n):
        r = (np.full(4, 0.25) @ mat(j))[0]
        for stop in range(j + 1, n + 1):
            lhs = np.sum(kernel * coords[..., j - 1] * coords[..., stop - 1])
            rhs = 16 * b * b * r * eta ** (stop - j) * u[stop]
            np.testing.assert_allclose(lhs, rhs, atol=3e-13)
