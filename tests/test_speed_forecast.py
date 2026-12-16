import numpy as np
from scipy.special import roots_legendre

from scripts import speed_forecast as s


def test_hidden_speed_and_fit():
    for seed in range(14):
        law = s.systems(seed)
        v = s.generate(seed, 1024, law, 0)
        np.testing.assert_array_equal(v, s.generate(seed, 1024, (*law[:2], -law[2]), 0))
        sensor, q, _ = s.fit(v)
        np.testing.assert_allclose([sensor, q], law[:2], atol=1e-8, rtol=0)
        _, error, ok = s.held(s.generate(seed, 256, law, 1), sensor, q)
        assert ok and error.max() < 3e-8


def test_spectral_against_quadrature_and_linear_projection():
    y = np.linspace(-np.pi, np.pi, 1024, endpoint=False)
    sensor, q, _ = s.systems(92)
    z, w = roots_legendre(768)
    v = np.r_[1 + 0.1 * z, -1 - 0.1 * z]
    for a, b in [(0, 0), (1, 4), (16, 4), (4, 16), (64, 64)]:
        mean = s.spectral(y, sensor, q, a, b)
        exact = sensor * np.exp(1j * b * s.features(y[:7], q, a, v)) @ np.tile(w / 4, 2)
        np.testing.assert_allclose(mean[:7], exact, rtol=0, atol=3e-13)
        d, weights = s.decoder.gaussian(3)
        pred = sensor * np.exp(1j * b * s.features(y, q, a, d))
        best, trace = s.optimal(q, a, b, d)
        assert np.linalg.norm(pred @ best - mean) <= np.linalg.norm(pred @ weights - mean) + 2e-11
        np.testing.assert_allclose((pred.conj().T @ mean).real / len(y), trace["rhs"], atol=3e-14)
        np.testing.assert_allclose(
            (pred.conj().T @ (pred @ best - mean)).real / len(y), 0.0, atol=1e-10
        )


def test_conditional_squared_risk():
    angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    y = np.arange(5) / 7
    sensor, q, _ = s.systems(48)
    mean = s.spectral(y, sensor, q, 2, 7)
    action = np.exp(-1j * y)
    speeds, w = s.decoder.readout_paths.rule(96)
    goal = sensor * np.exp(7j * s.features(y, q, 2, speeds))
    observed = ((goal - action[:, None])[:, :, None] * np.exp(1j * angles)).real
    floor, excess = s.risks(action, mean)
    np.testing.assert_allclose((observed**2).mean(-1) @ w, floor + excess, atol=1e-14, rtol=0)
