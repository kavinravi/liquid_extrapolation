import numpy as np
import pytest
from scipy.integrate import quad

import curves as c
from scripts import curves_fit as fit


def test_projection_and_derivative_from_independent_density():
    r = np.linspace(0, 24, 121)
    for d in (False, True):

        def wave(t, a):
            return (-t * np.sin(a * t) if d else np.cos(a * t)) * 0.75 * (1 - t * t)

        ref = [quad(wave, -1, 1, args=(z,), epsabs=1e-13)[0] for z in r]
        np.testing.assert_allclose(fit.characteristic(r, d), ref, atol=2e-15, rtol=2e-13)


@pytest.mark.parametrize("law", c.LAWS)
def test_harmonic_estimator_and_gradient(law):
    seed = 61290
    sys = c.system(seed, law)
    n = 16384
    x = c.generate(seed, True, n, 4, 3)
    y = c.observe(x, sys) + c.mixing.noise(seed, n)
    axis, weights, _ = fit.moment(x, y, 7)
    np.testing.assert_array_equal(axis, sys.axes)
    theta = 2 * np.pi * np.arange(2048) / 2048
    f = fit.basis(theta, 7)
    np.testing.assert_allclose(f.T @ f / len(f), np.eye(15), atol=2e-15)
    truth = np.stack(
        [sys.field(np.full(len(theta), a), theta).T @ f / len(theta) for a in range(4)]
    )
    assert np.sqrt(np.mean((weights - truth) ** 2)) < 0.08
    inputs = c.generate(seed + 1, False, 512, 10, 3)
    pred = fit.rollout(inputs, axis, truth)
    if law != "loops":
        np.testing.assert_allclose(pred, c.observe(inputs, sys), atol=2e-11, rtol=0)
    rng = np.random.default_rng(13)
    v = rng.normal(size=truth.shape)
    v /= np.linalg.norm(v)
    err, g, gram = fit.objective(x[:128], y[:128], axis, weights)
    h = 1e-7

    def predict(sign):
        return fit.rollout(x[:128], axis, weights + sign * h * v)

    a, b = predict(1), predict(-1)
    d = (a - b) / (2 * h)
    np.testing.assert_allclose(v.ravel() @ gram @ v.ravel(), d @ d, rtol=1e-7)
    np.testing.assert_allclose(g @ v.ravel(), d @ ((a + b) * 0.5 - y[:128]), rtol=1e-6)
    assert err > 0


def test_speed_projection_selection_and_uncertainty():
    rng = np.random.default_rng(61993)
    v = rng.normal(size=(4, 5, 5))
    v[0, :, 1:] = 0
    z = fit.smooth(v)
    assert np.array_equal(z[:, :, 0], v[:, :, 0])
    grid = fit.basis(np.arange(100) * np.pi / 50, 2, True)
    speed = (z @ grid.T) ** 2
    np.testing.assert_allclose(speed.sum(1).mean(1), [0, 1, 1, 1], atol=2e-14, rtol=0)
    x = c.generate(61993, True, 4096, 4, 0.75)
    u = c.system(61993, "circle")
    y = c.observe(x, u) + c.mixing.noise(61993, len(x))
    a, cov, tr = fit.estimate(x, y, u.axes, v * 0, 0.2, 5)
    mask = fit.select(a, cov, len(x))
    assert mask[:, :, 1:3].all() and not mask[:, :, [0, 3, 4]].any()
    b, cov1, tr = fit.estimate(x, y, u.axes, a, 0.2, 3, mask)
    assert not b[~mask].any() and not cov1[~mask.ravel()].any()
    p = fit.forecast(x[:64], u.axes, b, cov1)
    assert (abs(p["soft"]) <= abs(p["point"])).all()
    assert np.all(np.diff(tr["trace"][tr["accepted"], mask.sum()]) < 0)
