import numpy as np
import pytest
import torch

import torus
from harness import TASKS
from scripts import endpoint as e, endpoint_grid as g
from scripts.orbit_forecast import integrate
from tests.test_endpoint import shear
from torus.models import Line


@pytest.mark.parametrize("band,degree", [(1, 0), (2, 4), (3, 3)])
def test_fourier_normal_equations_and_independent_zero_column(band, degree):
    rng = np.random.default_rng(2345)
    x = rng.uniform(size=(1403, 2))
    t = 1 + rng.random(len(x))
    y = rng.normal(size=(len(t), 3))
    y[:, 2] = 0
    data = e.moments(x, t, y, band + 1, degree + 1)
    design = e.moments(x, t, y[:, 2:] + 1, 2 * band, 2 * degree)
    coef, path = g.regression(design, data, band, degree)
    np.testing.assert_allclose(coef, e.project(design, data, band, degree), atol=5e-11)
    solo, _ = g.regression(design, data[..., :1], band, degree)
    np.testing.assert_allclose(solo, coef[..., :1], atol=1e-13)
    np.testing.assert_array_equal(path[:, 2], 0)
    assert path[-1].max() <= 1e-10
    with pytest.raises(ValueError, match="Missing"):
        g.regression(design, data, band, degree + 1)


def test_inversion_in_space():
    coef, _, truth = shear(0.86, -0.3, 0.7)
    means, rates = e.arguments(coef, None, "basic")
    beta, info = g.invert(means[0], rates[0], 32, 1)
    truth[len(truth) // 2, 0] -= 1
    np.testing.assert_allclose(beta.reshape(-1, 2), truth, atol=2e-15)
    assert info["smallest"] > 0.01
    with pytest.raises(ValueError, match="Grid too small"):
        g.invert(means[0], rates[0], 3, 1)


@pytest.mark.parametrize("band", [2, 4, 8])
def test_separable_evaluation(band):
    rng = np.random.default_rng(1912)
    k = e.waves(band)
    beta = rng.normal(size=k.shape) + 1j * rng.normal(size=k.shape)
    beta = (beta + beta[::-1].conj()) * 0.002
    x = rng.random((201, 2))
    A = g.real_matrix(beta)
    p = np.exp(2j * np.pi * x @ k.T) @ beta
    np.testing.assert_allclose(g.velocity(x, A), p, atol=1e-14)
    if band <= 4:
        t = 3 * rng.random(len(x))
        y, _ = g.simulate(x, t, A)
        with torus.installed(), torch.inference_mode():
            m = Line(TASKS["torus_cells_unit"], 32, rule="mean", steps=8, band=band).double()
            q, _ = integrate(e.assign(m, beta), torch.from_numpy(x), torch.from_numpy(t))
            np.testing.assert_allclose(y, q.numpy(), atol=2e-11, rtol=2e-11)
