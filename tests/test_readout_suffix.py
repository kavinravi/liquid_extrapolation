import numpy as np
import pytest
from scipy.special import j1

from scripts import readout_suffix as s
import readouts as r


def params():
    drift, shear, sensor = r.system(83, "fullp")
    phase = np.arctan2(*sensor[0, ::-1]) / r.TAU
    return np.r_[drift[0, 0], phase, drift[1], shear[1, 0]], sensor[1], drift[0, 1]


def test_displacement_and_derivative():
    theta, _, _ = params()
    rng = np.random.default_rng(414)
    x = rng.random(17)
    t = rng.uniform(1, 2, len(x))
    delta, J = s.displacement(x, t, theta[2:], True)
    y, gradient = s.displacement(x, t, theta[2:])
    np.testing.assert_array_equal(y, delta)
    for v, g in zip(np.eye(4) * 1e-6, J.T, strict=True):

        def f(h):
            return s.displacement(x, t, theta[2:] + h)[0]

        np.testing.assert_allclose(g, (f(v) - f(-v)) / 2e-6, rtol=0, atol=5e-10)
    a, b = [s.displacement(x + h, t, theta[2:])[0] for h in (1e-6, -1e-6)]
    np.testing.assert_allclose(gradient, (a - b) / 2e-6, rtol=0, atol=5e-10)


def test_both_orders_and_single_suffix_against_independent_model():
    params0, coef, d = params()
    law = r.system(83, "fullp")
    x = r.generate(171, "switch", 128)
    z, y, t, a = (
        x[:, 0, 0].astype(float),
        x[:, 0, 1].astype(float),
        2 * x[:, 0, -1].astype(float),
        x[:, 0, 2].astype(float),
    )
    pred = s.predict((z, y, t, a), d, params0, coef)
    np.testing.assert_allclose(pred, r.simulate(x, law)[1], rtol=0, atol=2e-14)
    mu, basis, _ = s.model(z, y, t * 2, t, d, params0)
    np.testing.assert_allclose((mu + basis @ coef)[a == 0], pred[a == 0], atol=1e-14)
    cal = np.array([d])
    row = s.profiles((z, y, t * 2, t, mu + basis @ coef), cal, params0)[0]
    np.testing.assert_allclose(row[1:3], coef, rtol=0, atol=1e-13)
    assert row[3] < 1e-20


def test_mixed_harmonic_formula():
    param, coef, d = params()
    p, psi, u, k, c, h = param
    phi = np.arctan2(h, c) / r.TAU
    z = np.arange(64) / 64
    x, y = [v.ravel() for v in np.meshgrid(z, z)]
    t = np.full(len(x), 1.3)
    for b in (0.0, 0.0625, 0.25, 0.5):
        mu, basis, _ = s.model(x, y, t, b, d, param)
        moment = 2 * np.mean((mu + basis @ coef) * np.exp(-1j * r.TAU * (x + y)))
        ell = b * np.hypot(c, h) * np.sinc(k * b)
        target = (
            1j
            * j1(r.TAU * ell)
            * np.exp(1j * r.TAU * ((p + d) * (1.3 - b) + u * b + k * b / 2 - psi - phi))
        )
        np.testing.assert_allclose(moment, target, atol=2e-15)


def test_profile_estimation_from_noiseless_calibration():
    gen = np.random.default_rng(888)
    param, _, _ = params()
    x, y, v = gen.random((3, 3072))
    t = 1 + v
    a = np.cos(r.TAU * (x + param[0] * t - param[1]))
    z = np.cos(r.TAU * (x + s.displacement(y, t, param[2:])[0] - param[1]))
    theta, trace, btrace = s.calibrate((x, y, t, a), (x, y, t, z))
    np.testing.assert_allclose(theta, param, rtol=0, atol=2e-12)
    assert trace.shape == (7, 3) and btrace.shape == (11, 5)
    b = np.where(v > 0.5, 0.25, 0.0)
    for d in (-1.0, 1.0, -0.966, 1.028):
        truth = s.model(x, y, t, b, d, theta)[0]
        for g in (None, np.zeros(2)):
            row, path = s.fit((x, y, t, b, truth), abs(d) == 1.0, theta, g)
            assert row[0] == pytest.approx(d, abs=1e-8)
            assert row[3] < 1e-12
            assert len(path) == (2 if abs(d) == 1.0 else 21)
    with pytest.raises(ValueError, match="hypotheses"):
        s.sign_average(None, param, path, 0.25)


def test_half_probability_for_invisible_sign():
    theta, _, _ = params()
    rng = np.random.default_rng(6)
    x, y, t = rng.uniform(size=(3, 128))
    b = np.zeros_like(x)
    obs = s.model(x, y, 1 + t, b, 1.0, theta)[0]
    _, path = s.fit((x, y, 1 + t, b, obs), True, theta, np.zeros(2))
    test = x, y, 0.5 + t / 2, b
    out, w = s.sign_average(test, theta, path, 0.25)
    assert w == 0.5
    truth = np.stack([s.predict(test, d, theta, np.zeros(2)) for d in (-1, 1)])
    np.testing.assert_allclose(out, truth.mean(0), atol=1e-15)
