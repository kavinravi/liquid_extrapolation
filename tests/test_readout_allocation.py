import numpy as np
from scipy.integrate import quad
import pytest

from scripts.readout_allocation import expected_kl, risk, NOISE, SIZE


def test_binary_channel_sufficient_statistic_and_convexity():
    for a in (0.0, 0.1, 1.0, 5.0, 15.0, 40.0):

        def integral(z):
            return np.exp(-z * z / 2) / np.sqrt(2 * np.pi) * (1 - np.tanh(a + np.sqrt(a) * z) ** 2)

        check = quad(integral, -12, 12, epsabs=1e-14)[0]
        assert risk(a) == pytest.approx(check, abs=1e-13)
    u = risk(np.linspace(0, 30, 500))
    assert (np.diff(u) < 0).all() and (np.diff(u, n=2) > 0).all()
    with pytest.raises(ValueError):
        risk(-0.2)


def test_divergence_from_phase_quadrature():
    for k in (0.31, 0.41):
        a = 0.44
        v = np.cos(2 * np.pi * np.arange(64) / 64)
        for b in (0.0, 1 / 32, 1 / 8, 0.5):
            ell = a * b * np.sinc(k * b)
            difference = 2 * np.sin(np.pi * ell * (v[:, None] - v))
            noise = 2 * NOISE**2
            expected = 0.5 * np.mean(difference**2) / noise
            np.testing.assert_allclose(
                expected_kl(a, k, 0.06, b, 1), expected + SIZE * 0.06**2 / noise, atol=5e-14, rtol=0
            )
        levels = [expected_kl(a, k, 0, 1 / np.sqrt(m), m) for m in (4, 64, 1024)]
        assert levels[0] < levels[1] < levels[2] < np.pi**2 * a * a / NOISE**2
