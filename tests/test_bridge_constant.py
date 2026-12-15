from itertools import product

import numpy as np
import pytest

from scripts.bridge_constant import decode, design, sensitivity
from scripts.bridges import exact, updates


@pytest.mark.parametrize("size", [2, 4])
def test_best_against_complete_path_sum(size):
    n, k, q = 8, 1, 1
    m = n // size
    x = np.random.default_rng(size).normal(size=(n, 6))
    plan = design(n, k, q, m)
    d = decode(x, k, q, m, plan, True)
    paths = np.array(list(product([-1, 1], repeat=n)))
    basis = plan["basis"]
    p = np.kron(np.eye(m), basis @ basis.T)
    mass = np.prod(1 + np.exp(-k / n) * paths[:, :-1] * paths[:, 1:], axis=1)
    for i in range(x.shape[1]):
        w = mass * np.exp(-0.5 * np.sum(((x[:, i] - np.sqrt(q / n) * paths) @ p) ** 2, axis=1))
        assert w @ paths[:, -1] / w.sum() == pytest.approx(d["best"][i], abs=2e-14)
    np.testing.assert_allclose(d["original"], updates(x, k, q, m)[0], atol=2e-14)
    if size == 2:
        np.testing.assert_allclose(d["best"], exact(x, k, q)[0], atol=2e-14)
        assert plan["fraction"] == pytest.approx(1)


def test_same_statistics_and_dense_form():
    n, k, q, m = 160, 2, 8, 16
    count = n // m
    x = np.random.default_rng(8).normal(size=(n, 15))
    plan = design(n, k, q, m)
    d = decode(x, k, q, m, plan)
    p = plan["basis"] @ plan["basis"].T
    projected = (p @ x.reshape(m, count, -1)).reshape(n, -1)
    second = decode(projected, k, q, m, plan)
    for key in ("adjusted", "original", "reduced", "left", "right"):
        np.testing.assert_allclose(d[key], second[key], atol=1e-14)
    assert not np.allclose(d["full"], second["full"])
    t = np.arange(1, count + 1) / count
    kernel = 4 * (np.minimum.outer(t, t) - np.outer(t, t))
    for key, a in (("full", kernel), ("reduced", p @ kernel @ p)):
        block = x.reshape(m, count, -1)
        ref = ((block * (a @ block)).sum(1) - np.trace(a)) / count
        np.testing.assert_allclose(d[key], ref, atol=1e-14)


def test_jump_sensitivity_and_limit():
    n, k, q, m = 64, 4, 4, 8
    x = np.random.default_rng(17).normal(size=(n, 7))
    h, effect = sensitivity(x, k, q)

    def forecast(index, delta):
        y = np.zeros(7)
        for i, v in enumerate(x):
            y = np.tanh(np.arctanh(y * np.exp(-k / n)) + np.sqrt(q / n) * v)
            if i == index:
                y *= 1 - 2 * delta
        return y

    np.testing.assert_allclose(h, forecast(0, 0), atol=1e-13)
    for index in (0, n // 2, n - 2, n - 1):
        eps = 1e-6
        d = (forecast(index, eps) - forecast(index, -eps)) / (2 * eps)
        np.testing.assert_allclose(effect[index], d, atol=2e-9)
    assert design(512 * 1024, k, q, 1024)["fraction"] == pytest.approx(0.65, abs=2e-5)
    with pytest.raises(ValueError):
        decode(x, k, 32, m, design(n, k, 32, m))
