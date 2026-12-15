import numpy as np
import pytest
from scipy.signal import lsim

from scripts.drive_refs import design, fit, physical, predict, step


def test_physical_filter_against_continuous_simulation():
    rng = np.random.default_rng(9811)
    u = rng.normal(size=(3, 30))
    gain, r, b, w = params = (0.45, 1.73, 0.27, 2.01)
    t = np.arange(151) * 0.2
    coeff = ([gain * r * (b * b + w * w)], np.convolve([1, r], [1, 2 * b, b * b + w * w]))
    vals = physical(design(u, 30), params, np.arange(1, 6) / 5)
    np.testing.assert_allclose(vals[:, :, 4], predict("physical", params, u))
    assert abs(step(0, params)) < 1e-13
    for row, p in zip(u, vals, strict=True):
        _, y, _ = lsim(coeff, np.r_[np.repeat(row, 5), 0.0], t, interp=False)
        np.testing.assert_allclose(p.ravel(), y[1:], atol=1e-12)
    with pytest.raises(ValueError):
        fit(u, u)


def test_multistarts_on_known_system():
    u = np.random.default_rng(6571).uniform(-2, 2, (5, 50))
    y = abs(predict("physical", (0.73, 1.2, 0.35, 2.3), u))
    params, attempts, trace = fit(u, y)
    assert len(attempts) == 51 and len(trace) == 102
    np.testing.assert_allclose(abs(predict("physical", params["physical"], u)), y, atol=1e-8)
    assert any(r["success"] and r["rmse"] < 0.02 for r in attempts if r["method"] == "rectified")
