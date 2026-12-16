from itertools import product

import numpy as np
import pytest

from scripts import rank_test as rank


def test_time_ranks_are_causal():
    x = np.random.default_rng(90).normal(size=(2, 64, 4))
    widths = (1, 4, 16, 64)
    stream = rank.arrival(x, widths)
    for m in widths:
        fixed = rank.ranks(x, m)
        for i in range(x.shape[1]):
            start = i // m * m
            now = (x[:, start:i] < x[:, i : i + 1]).sum(1)
            full = (x[:, start : start + m] < x[:, i : i + 1]).sum(1)
            np.testing.assert_array_equal(now, stream[m][:, i])
            np.testing.assert_array_equal(full, fixed[:, i])
    with pytest.raises(ValueError, match="Tied"):
        rank.ranks(np.ones_like(x), 4)
    with pytest.raises(ValueError):
        rank.arrival(x, [3])


@pytest.mark.parametrize("law", rank.LAWS)
def test_filter(law):
    d, r = rank.compare(law, 36, 16, 7)
    assert len(r) == 18
    np.testing.assert_array_equal(d["m1_out"][:, 3:], 0)
    np.testing.assert_array_equal(d["m16_out"][:, 2], d["m16_out"][:, 3])
    assert np.any(d["m16_prefix"][:, 1] != d["m16_prefix"][:, 2])
    n = 5
    x = d["x"][:, :n]
    a = np.asarray(rank.GAINS)[d["keys"][:n]] / 4
    inc = a * rank.interaction(law, *x)
    p = np.array(list(product((-1, 1), repeat=n)))
    prior = np.prod(1 + p[:, :-1] * p[:, 1:] * np.exp(-rank.RATE / 16), axis=1)
    mass = prior[:, None] * np.exp(p @ inc)
    np.testing.assert_allclose(rank.terminal(inc, 16), (p[:, -1] @ mass) / mass.sum(0), atol=1e-13)


def test_adjoint_two_readings():
    # Direct integration over both pairs for one two-reading segment. The normal term averages to zero.
    x, weights = np.polynomial.legendre.leggauss(28)
    u, v = np.meshgrid(x, x, indexing="ij")
    u, v = u.ravel(), v.ravel()
    p = np.outer(weights, weights).ravel() / 4
    gain = np.array([0.23, -0.27])
    q = gain[:, None] * (1 - u * u) * np.sqrt(6) * np.sin(np.pi * v)
    ell = gain[:, None] * rank.interaction("wave", u, v) / np.sqrt(2)
    a = np.exp(-rank.RATE / 2)
    y = np.tanh(ell[0][:, None])
    target = np.tanh(ell[1] + np.arctanh(a * y))
    t = (q[0][:, None] + q[1]) / 2
    adj = -2 * (u[:, None] + u) * t - u[:, None] * q[0][:, None] - u * q[1]
    h = 1 - target**2
    h0 = h * a * (1 - y * y) / (1 - (a * y) ** 2)
    diagonal = (h0 * q[0][:, None] ** 2 + h * q[1] ** 2) / (2 * np.sqrt(2))
    value = p @ diagonal @ p
    assert value > 0.01
    np.testing.assert_allclose(p @ (-target * adj) @ p, value, atol=1e-11, rtol=0)
