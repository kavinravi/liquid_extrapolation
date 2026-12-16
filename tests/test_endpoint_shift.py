import numpy as np
import pytest

from scripts import endpoint_shift as s
from scripts.endpoint_convergence import trend


@pytest.mark.parametrize("weight", s.WEIGHTS)
def test_shifted_translation(weight):
    drift = np.array([-0.2, 0.17])
    model = trend(1, 19, drift)
    rng = np.random.default_rng(81)
    x = rng.random((10, 2))
    t = rng.random(10)
    pred, trace = s.advance(x, t, model, weight, drift, s.inverse(model, weight), 2)
    np.testing.assert_allclose(pred, t[:, None] * drift, atol=2e-15)
    np.testing.assert_array_equal(trace[..., 4], 1.0)
    with pytest.raises(ValueError, match="Invalid shift"):
        s.window(np.array([0.501]), 19, weight)


@pytest.mark.parametrize("weight", s.WEIGHTS)
def test_shift_under_nonlinear_change_of_coordinates(weight):
    # (x,y) -> (x,y-.2 sin(2 pi x)) conjugates the shear to translation.
    nodes, w = s.leggauss(40)
    t = 1.5 + 0.5 * nodes
    wave = -0.1j * (np.exp(2j * np.pi * t) - 1)
    m = np.zeros((3, 3, 20, 2), complex)
    m[2, 1, :, 1] = (w / 2 * wave) @ s.e.time_basis(t, 19)
    m[0, 1] = m[2, 1].conj()
    rng = np.random.default_rng(817)
    x = rng.random((36, 2))
    h = 3 * rng.random(len(x))
    truth = 0.2 * (np.sin(2 * np.pi * (x[:, 0] + h)) - np.sin(2 * np.pi * x[:, 0]))
    pred, path = s.advance(x, h, m, weight, np.zeros(2), s.inverse(m, weight), 6)
    np.testing.assert_allclose(pred[:, 0], 0, atol=3e-15)
    np.testing.assert_allclose(pred[:, 1], truth, atol=3e-13)
    assert np.abs(path[:, -1, :, 2:4]).max() < 1e-13
