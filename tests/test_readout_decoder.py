import numpy as np
import pytest

import readouts as r
from scripts import readout_decoder as decoder
from scripts.readout_paths import paths, rule


@pytest.mark.parametrize("n", [1, 2, 5, 12, 32, 48, 64])
def test_symmetric_gauss_and_interpolation(n):
    d, w = decoder.gaussian(n)
    assert np.all(w > 0) and len(np.unique(d)) == 2 * n and np.all((abs(d) > 0.9) & (abs(d) < 1.1))
    v, mass = rule(128)
    actual = w @ decoder.basis(d, 2 * n)
    truth = mass @ decoder.basis(v, 2 * n)
    np.testing.assert_allclose(actual, truth, atol=1e-13, rtol=0)
    L = decoder.interpolate(d, v)
    np.testing.assert_allclose(L @ decoder.basis(d, n), decoder.basis(v, n), atol=3e-13)
    np.testing.assert_allclose(mass @ L, w, atol=1e-13, rtol=0)


def test_lift_and_equal_readout_interpolation():
    theta = np.array([[0.34, 0, 0, 0, 0, 0], [0.9, 0.35, 0.26, 0.12, -0.09, 0.03]])
    alpha = np.array([-0.44, 0.79, 0, 0, 0, 0])
    d, w, L, mass = decoder.design(24)
    for k in r.SPLITS[1:]:
        x = r.generate(51012, k, 18)
        z = decoder.lift(x, theta, d)
        fixed, dense = decoder.decode(z, alpha, w, L, mass)
        measured = paths(x, theta, alpha, d)
        np.testing.assert_allclose(decoder.observe(z, alpha), measured, atol=8e-14, rtol=0)
        np.testing.assert_allclose(fixed, (measured @ L.T) @ mass, atol=8e-14, rtol=0)
        assert np.isfinite(dense).all()
