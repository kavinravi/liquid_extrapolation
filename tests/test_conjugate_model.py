import numpy as np
import pytest

from scripts import conjugate_model as cm


def test_periodic_translation_vanishes_at_anchor_steps_and_composes():
    u = np.geomspace(1e-9, 1.0, 1001)
    log_interval = np.log(4) * 0.475
    for c in ((0.55, 0.55), (-0.52, 0.50), (0.06, -0.54), (-0.55, -0.55)):
        first = cm.translate(u, 0.783, log_interval, c)[0]
        assert np.all(np.diff(first) > 0)
        second = cm.translate(first, -1.356, log_interval, c)[0]
        single = cm.translate(u, -0.573, log_interval, c)[0]
        np.testing.assert_allclose(single, second, rtol=1e-12, atol=0.0)
        for t in (-4, -1, 0, 1, 2):
            values, dx, dd, dc = cm.translate(u, t, log_interval, c)
            np.testing.assert_array_equal(values, u * np.exp(log_interval * t))
            np.testing.assert_array_equal(dx, 1)
            np.testing.assert_array_equal(dd, t)
            np.testing.assert_array_equal(dc, 0.0)
    assert np.all(cm.translate(np.zeros(1), 0.5, log_interval, (0.1, 0.3))[0] == 0.0)


@pytest.mark.parametrize("model", cm.MODELS)
def test_conditional_likelihood_gradient(model):
    rng = np.random.default_rng(40888)
    x = rng.uniform(0.01, 1, 153)
    z = np.r_[rng.uniform(0.0, 1.0, 103), np.zeros(20), np.ones(30)]
    count = rng.integers(1, 20, size=len(z))
    y = rng.uniform(-1.0, 1.0, len(z)) * count
    _, _, sd, limits = cm.layout(model)
    w = rng.uniform(-1.0, 1.0, len(sd)) * sd
    penalty = cm.regularizer(model)

    def evaluate(v):
        return cm.objective(v, model, penalty, x, z, count, y)

    v, g = evaluate(w)
    step = 5e-6
    exact = [
        (evaluate(w + dv)[0] - evaluate(w - dv)[0]) / (2 * step) for dv in step * np.eye(len(w))
    ]
    np.testing.assert_allclose(g, exact, atol=2e-6, rtol=2e-6)
    lo = np.zeros_like(w)
    base = cm.response(lo, model, x, z)[0]
    np.testing.assert_allclose(base, 0.4 * 2**z * x, rtol=1e-13)
    assert v > 0 and len(g) == len(limits)


def test_binning_and_sufficient_counts():
    x = np.array([[-0.1, 0.2], [0.1, 0.2], [0.3, -0.4], [-0.3, 0.2]])
    y = np.array([[[-1, -1], [1, 1], [-1, -1], [-1, 1]]])
    t = np.array([0.0, 0.5, 0.2, 1.0])[:, None]
    u, z, n, s = cm.training(x, t, y)
    assert n.sum() == x.size
    assert set(z) == {0.0, 0.5, 0.2, 1.0}
    np.testing.assert_allclose(n @ u, abs(x).sum())
    np.testing.assert_allclose(n @ z, 2 * t.sum())
    np.testing.assert_allclose(s.sum(), (y * np.sign(x)).sum())
