import numpy as np
import pytest

from passive import linear, predict, recover
from pulses.systems import H, LAWS, truth
from volume import reference


def commands(n, steps, seed=7, duration=H):
    x = np.ones((n, steps, 3))
    x[..., 0] = np.random.default_rng(seed).uniform(-1, 1, (n, steps))
    x[..., 2] = duration
    return x


@pytest.mark.parametrize("gain", [0.31, 0.56, 0.87])
def test_unknown_gain_and_linear_control(gain):
    x = commands(512, 8)
    rate = 4.3
    y = reference(x, "linear", rate, gain) - 1
    test = commands(8, 45, 21, 0.019)
    expected = reference(test, "linear", rate, gain) - 1
    for method in (recover, linear):
        fit = method(x[..., 0], y, H)
        assert abs(fit["gain"] - gain) < 5e-8
        np.testing.assert_allclose(fit["field"], rate * fit["grid"], atol=1e-5)
        np.testing.assert_allclose(predict(fit, test[..., ::2]), expected, atol=5e-8)
        if method == linear:
            # The QR reduction agrees with explicit trajectory error on a wrong fit too.
            a, b, rms = fit["trace"][0]
            check = reference(x, "linear", a, b) - 1
            np.testing.assert_allclose(rms, np.mean((y - check) ** 2) ** 0.5)


@pytest.mark.parametrize("law", ["abs", "cubic", "skew"])
def test_nonlinear_gain_and_subdivision(law):
    x = commands(1024, 12)
    gain = 0.71
    y = ((truth(x, law) - 1) * gain / 0.6).astype(np.float32)
    fit = recover(x[..., 0], y, H)
    assert abs(fit["gain"] - gain) < 3e-6
    assert np.all(np.diff(fit["field"]) > 0)
    interior = abs(fit["grid"]) <= 1.29
    q = fit["grid"][interior]
    np.testing.assert_allclose(fit["field"][interior], LAWS[law](q), atol=3e-4)
    a = commands(24, 37, 21, 0.03125)
    p = predict(fit, a[..., ::2])
    np.testing.assert_allclose(p, (truth(a, law) - 1) * gain / 0.6, atol=4e-6)
    b = a.repeat(4, 1)
    b[..., 2] /= 4
    np.testing.assert_allclose(
        predict(fit, b[..., ::2]).reshape(*p.shape, 4).mean(-1), p, atol=1e-11
    )
    a[:, 12:, 0] *= -1
    np.testing.assert_array_equal(predict(fit, a[..., ::2])[:, :12], p[:, :12])


def test_support_and_invalid_observations():
    x = commands(256, 6)
    u = x[..., 0]
    y = reference(x, "cubic") - 1
    fit = recover(u, y, H, gain=0.6, extend=False)
    assert np.max(abs(fit["support"])) <= 1
    assert fit["readings"] == len(x)
    for a, b in [(u, y * np.nan), (u, y[:, 1:]), (abs(u), y), (u * 2, y)]:
        with pytest.raises(ValueError):
            recover(a, b, H)
    with pytest.raises(ValueError, match="Noninvertible"):
        recover(u, y, H, gain=0.1)
    with pytest.raises(ValueError):
        predict(fit, x)


def test_repeated_extrema_are_boundary_knots_only():
    x = commands(1024, 12)
    x[::4, 0, 0] = -1
    x[1::4, 0, 0] = 1
    fit = recover(x[..., 0], reference(x, "linear") - 1, H)
    assert abs(fit["gain"] - 0.6) < 1e-7
    assert np.max(abs(fit["field"] - 2 * fit["grid"])) < 1e-4
