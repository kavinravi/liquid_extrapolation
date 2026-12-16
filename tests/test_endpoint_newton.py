import numpy as np

from scripts import endpoint as e, endpoint_grid as grid
from scripts.endpoint_correction import line_features
from scripts.endpoint_newton import step, tangent


def test_tangent_at_constant_drift():
    rng = np.random.default_rng(17559)
    x = rng.random((22, 2))
    t = 1 + rng.random(len(x))
    c = np.array([1.15, -0.1])
    beta = np.zeros((81, 2), complex)
    beta[40] = c - [1, 0]
    pred, D, _ = tangent(x, t, beta)
    np.testing.assert_allclose(pred, t[:, None] * (c - [1, 0]), atol=2e-14)
    expected = np.kron(line_features(x, t, c, 4), np.eye(2))
    np.testing.assert_allclose(D, expected, atol=2e-13)


def test_tangent_with_spatial_derivatives():
    rng = np.random.default_rng(17929)
    x = rng.random((27, 2))
    t = 1 + rng.random(len(x))

    def coef():
        z = rng.normal(size=e.waves(4).shape) + 1j * rng.normal(size=e.waves(4).shape)
        return 0.003 * (z + z[::-1].conj())

    beta, u = coef(), coef()
    h = 1e-4
    pred, D, _ = tangent(x, t, beta)

    def f(a):
        return grid.simulate(x, t, grid.real_matrix(a), tol=5e-13)[0]

    np.testing.assert_allclose(f(beta), pred, rtol=0, atol=3e-10)
    delta = (f(beta + h * u) - f(beta - h * u)) / (2 * h)
    np.testing.assert_allclose(D @ u.ravel(), delta.ravel(), rtol=0, atol=5e-8)


def test_newton_step_and_no_improvement():
    rng = np.random.default_rng(1734)
    x = rng.random((180, 2))
    t = 1 + rng.random(len(x))
    beta = np.zeros((81, 2), complex)
    answer, row, _ = step(x, t, t[:, None] * np.array([0.15, -0.10]), beta)
    assert row["rank"] == 162 and row["alpha"] == 1.0
    np.testing.assert_allclose(answer[40], [0.15, -0.10], atol=1e-13)
    y = tangent(x, t, beta)[0]
    kept, row, raw = step(x, t, y, beta)
    assert row["alpha"] == 0 and "trial5" in raw
    np.testing.assert_array_equal(kept, beta)
