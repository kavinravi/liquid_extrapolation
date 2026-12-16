import numpy as np
import pytest
from numpy.polynomial import legendre as leg

import readouts as r
from scripts import endpoint as e, readout_fit as f


def test_moments_and_derivatives():
    a, d = f.tests(13, 1)
    b, h = e.weights()
    np.testing.assert_allclose(a[0, :4], b[0], rtol=0, atol=3e-14)
    np.testing.assert_allclose(d[0, :4], h[0], rtol=0, atol=3e-14)
    w, dw = f.tests(12, 7)
    P = np.eye(13) * np.sqrt(1 + 2 * np.arange(13))
    D = leg.legder(P, scl=2) / np.sqrt(1 + 2 * np.arange(12))[:, None]
    np.testing.assert_allclose(-dw, w[:, :-1] @ D, rtol=0, atol=2e-13)
    with pytest.raises(ValueError):
        f.tests(5, 5)


def test_projection_against_explicit_regression():
    rng = np.random.default_rng(606)
    x, t = rng.random((300, 2)), rng.uniform(1, 2, 300)
    y = rng.normal(size=(300, 3))
    proj = f.Projection(x, t, 2, 4)
    phi = np.exp(1j * r.TAU * x @ e.waves(2).T)[:, :, None] * e.time_basis(t, 4)[:, None]
    target = np.linalg.lstsq(phi.reshape(len(x), -1), y, rcond=None)[0]
    np.testing.assert_allclose(proj.project(proj.sample(y)).reshape(-1, 3), target, atol=2e-13)


def quadrature(axis, theta, coef):
    nodes, w = leg.leggauss(32)
    x = np.arange(32) / 32
    xy = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    u = 1.5 + nodes / 2
    z = f.advance(np.tile(xy, (len(u), 1)), np.repeat(u, len(xy)), theta, axis)
    y = (f.sensor(z) @ coef).reshape(len(u), -1)
    basis = np.exp(-1j * r.TAU * xy @ e.waves(6).T)
    values = ((y @ basis).T / len(xy)) @ (e.time_basis(u, 13) * w[:, None] / 2)
    return values.reshape(13, 13, 14)


@pytest.mark.parametrize("axis", f.AXES)
def test_population_equation_and_sensor_cancellation(axis):
    truth = np.array([0.53, 0.81, 0.18, -0.1, 0.03, 0.02])
    sensor = np.array([0.7, 0.8, -0.09, 0.58, 0.24, 0.32])
    R = quadrature(axis, truth, sensor)
    result, tab = f.recover(R, rcond=1e-8)
    loss, n, theta, inv, k, s = result
    assert n == axis and k == len(theta) and s[-1] > 1e-5 and loss < 1e-10
    assert tab.shape == (4, 16)
    np.testing.assert_allclose(theta, truth, rtol=0, atol=1e-10)
    other = np.array([-0.21, 0.51, 0.3, 0.05, -0.08, 0.15])
    for coef in (sensor, np.zeros(6), sensor[::-1]):
        delta = R - quadrature(axis, other, coef)
        M, b = f.equation(delta, axis)
        np.testing.assert_allclose(other + inv @ (b - M @ other), truth, rtol=0, atol=1e-10)


def test_blind_rank_loss_and_weak_identification():
    v = np.array([0.51, -0.99, 0.0, 0.0, 0.0, 0.0])
    for rho in (0.0, 0.06):
        R = quadrature((1, 0), v, [0.4, -0.8, rho, 0.0, 0.0, 0.0])
        (_, _, theta, _, rank, _), _ = f.recover(R, axes=[(1, 0)])
        if rho:
            assert rank == 6
            np.testing.assert_allclose(theta, v, atol=1e-12)
        else:
            assert rank == 1
            np.testing.assert_allclose(theta, [v[0], 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-12)


def test_independent_closed_form_and_sensor_fit():
    x = r.generate(102, "train", 180)
    drift, shear, coef = p = r.system(51, "ripple")
    axes = np.eye(2, dtype=int)
    theta = np.column_stack((drift, shear.reshape(2, 4) * np.array([1, -1])[:, None]))
    _, y = r.simulate(x, p)
    j = x[:, 0, 2].astype(int)
    w, res, _ = f.calibrate(
        x[:, 0, :2].astype(float), x[:, 0, -1].astype(float) * 4, j, y, theta, axes, "three"
    )
    np.testing.assert_allclose(w, coef.ravel(), atol=1e-13)
    assert abs(res).max() < 5e-14
    for split in r.SPLITS:
        inputs = r.generate(61, split, 16)
        a, b = f.forecast(inputs, theta, axes, w, "three")
        u, v = r.simulate(inputs, p)
        np.testing.assert_allclose(a, u, rtol=0, atol=2e-12)
        np.testing.assert_allclose(b, v, rtol=0, atol=2e-11)
