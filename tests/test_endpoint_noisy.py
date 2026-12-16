import numpy as np
import pytest

from scripts import endpoint_noisy as s


@pytest.mark.parametrize("family", s.FIELDS)
@pytest.mark.parametrize("power", [10, 19])
def test_nonlinear_velocity_and_composition(family, power):
    c, H, _ = s.system(47300, power, family)
    x = np.linspace(-0.79, 1.76, 431)
    y, v = s.motion(x, 1.34, c, H)
    last, _ = s.motion(x + y, 0.96, c, H)
    together, _ = s.motion(x, 2.3, c, H)
    np.testing.assert_allclose(y + last, together, atol=2e-13, rtol=0)
    d, _ = s.motion(x, 1e-5, c, H)
    b, _ = s.motion(x, -1e-5, c, H)
    np.testing.assert_allclose((d - b) / 2e-5, v, atol=5e-9, rtol=1e-8)
    np.testing.assert_allclose(s.motion(x + 1.0, 1.34, c, H)[0], y, atol=3e-13, rtol=0)


def test_temporal_weights_and_spatial_phases():
    # Two identical stratified halves for an artificial response r sin(2 pi x).
    grid = np.arange(16) / 16
    t = 1 + (np.arange(1000) + 0.5) / 1000
    r = np.tile(np.repeat(t, len(grid)), 2)
    x = np.tile(grid, 2 * len(t))
    y = r * np.sin(2 * np.pi * x)
    m = s.moments(x, r, y[:, None], np.array([0.25, 0.50]), 3)
    np.testing.assert_allclose(m[0], m[1], atol=1e-15)
    for i, a in enumerate([1.25, 1.0, 1.5, 1.75]):
        np.testing.assert_allclose(
            s.series(m[0, :, i, 0], 3)[s.CELLS], a * np.sin(2 * np.pi * s.START), atol=5e-6
        )


def test_translation_and_lifted_inverse():
    ts = np.array(s.QUERIES)
    n = 1024
    m = np.zeros((2, 32, len(ts) + 2), complex)
    for b in (1.25, -0.8):
        pred, info, check = s.panel(m, b, ts, n)
        np.testing.assert_allclose(
            pred[:, :9], np.broadcast_to(ts[:, None, None] * b, pred[:, :9].shape), atol=2e-14
        )
        np.testing.assert_array_equal(pred[:, 9], 0)
        np.testing.assert_allclose(check["rate"], b)
        assert all(frac == 0 for *_, frac in info)
    m[0, 1, 0] = 1.5
    axis, frac = s.coordinate(m[0, :, 0], 3)
    assert frac > 0 and axis[0] == 0 and axis[-1] == 1 and np.diff(axis).min() > 0
