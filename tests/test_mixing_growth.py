import numpy as np
import pytest

from scripts import mixing_growth as g


def test_shear_integration():
    th = np.array([0, 0.1, 0.3, np.pi / 4])
    angle, loglength, w = g.directions(th, 12)
    assert angle.shape == loglength.shape == (4, 24)
    np.testing.assert_allclose(np.exp(2 * loglength) @ w, 1 + (9 / 6) / 2, rtol=5e-14)
    np.testing.assert_allclose((np.exp(loglength) * np.cos(angle)) @ w, np.cos(th), rtol=3e-14)
    np.testing.assert_allclose(
        (np.exp(loglength) * np.sin(angle)) @ w, np.sin(th), atol=1e-16, rtol=3e-14
    )


def test_spectral_bound_and_signs():
    _, data = g.estimate(8, 128, 64)
    result, arrays = g.uniform_residual(data["h"], data["g"], n=768, p=1024)
    assert result["angular"] + result["pulse"] < 1e-5
    np.testing.assert_allclose(arrays["residual"][:, ::12], -data["residual"], atol=4e-13, rtol=0)
    grid = np.outer(np.linspace(0, np.pi, 769), np.arange(769))
    np.testing.assert_allclose(
        np.cos(grid) @ arrays["coeff"].T, arrays["residual"].T, atol=5e-16, rtol=0
    )
    finer, _ = g.estimate(32, 256, 64)
    assert abs(finer["rate"] - data["h"][0]) < result["rate_error"]
    assert abs(finer["spread"] - np.sqrt(data["g"][0])) < result["spread_error"]


def test_refuse_bad_series():
    with pytest.raises(ValueError, match="Coefficient limits"):
        g.uniform_residual(np.ones(3), np.zeros(2), n=15, p=24)
