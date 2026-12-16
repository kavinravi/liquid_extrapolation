import numpy as np
import pytest

from scripts import clock_holdout as h


def test_linear_gradient():
    x = np.random.default_rng(37998).normal(size=(6, 16)) * 0.22
    signs = np.sign(x)
    par = np.array([1.7, 1.2])
    a, b = h.linear_loss(par, x, signs)
    v = 0.0
    y = []
    for col in x.T:
        v = np.exp(-par[0] * h.H0) * v + par[1] * col
        y.append(np.tanh(v))
    np.testing.assert_allclose(a, np.mean((np.array(y).T - signs) ** 2))

    def value(z):
        return h.linear_loss(z, x, signs)[0]

    g = [(value(par + d) - value(par - d)) / 2e-6 for d in 1e-6 * np.eye(2)]
    np.testing.assert_allclose(g, b, atol=1e-9)
    theta, trace = h.fit_linear(x, signs, par[0])
    assert value(theta) <= trace[0, 2] and np.isfinite(trace).all()


def test_independent_density():
    seed = 37992
    law = h.system(seed)
    raw = dict(shape=law[0], rate=law[1], power=law[2])
    raw["test"] = np.random.default_rng(317).random((4, 5, 35))
    h.ce.test_bank(raw["test"], law, raw)
    h.check_density(raw)
    raw["density"][1, 0] += 0.001
    with pytest.raises(AssertionError):
        h.check_density(raw)


def test_holdout_intervals(monkeypatch):
    monkeypatch.setattr(h, "SEEDS", range(5))
    data = [
        dict(seed=i, world=w, model=m, mse=i + 1, floor=7, linear=i + 2, refit=i + 3)
        for i in h.SEEDS
        for m in h.METHODS
        for w in h.ce.WORLDS
    ]
    out = h.summarize(data)
    assert len(out) == 60
    primary = [r for r in out if "sim_low" in r]
    assert len(primary) == 15 and all(r["mean"] == 4 and r["sim_low"] < r["low"] for r in primary)
    with pytest.raises(ValueError):
        h.summarize(data + [data[-1]])
