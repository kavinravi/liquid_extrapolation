import numpy as np
import pytest

from exchange import calibration, simulate
from scripts.exchange_reference import centers, estimate, positions


@pytest.mark.parametrize("design", ["nominal", "end", "mid"])
def test_position_design_and_recovery(design):
    x = calibration(np.random.default_rng(48017), 512, design).astype(float)
    params = np.array([0.22, -0.19, -0.79])
    y, J = positions(x, params)
    truth = simulate(x, (params[:2], params[2], 0))[0]
    np.testing.assert_allclose(y, truth, rtol=0, atol=5e-15)
    for i, h in enumerate(np.eye(3) * 1.0e-5):
        diff = positions(x, params + h)[0] - positions(x, params - h)[0]
        np.testing.assert_allclose(J[..., i], diff / 2.0e-5, atol=2.0e-10, rtol=0)
    fit, log, se = estimate(x, truth)
    np.testing.assert_allclose(fit[:2], params[:2], atol=1e-10, rtol=0)
    if design == "nominal":
        assert fit[2] == 0 and se is None
    else:
        assert abs(fit[2] - params[2]) < 1.0e-6
        assert se > 0
    assert log[-1, 3] < 1.0e-18


def test_angular_average_information():
    angles = 2 * np.pi * np.arange(16) / 16
    a, b, c = np.meshgrid(angles, angles, [0, 1])
    x = np.ones((a.size, 2, 6))
    x[:, 0, 0] = a.ravel()
    x[:, 0, 1] = b.ravel()
    x[:, 0, 3] = 0
    x[:, 1, 3] = c.ravel()
    x[:, 0, 5] = 0.81
    x[:, 1, 4] = 0.5
    p = np.array([0.18, -0.09, -0.54])
    J = positions(x, p)[1].reshape(-1, 3)
    information = J.T @ J / len(x)
    t = np.pi / 4
    r = np.sin(0.81 * np.pi / 2)
    e = np.cos(0.81 * np.pi / 2)
    A = t * r * (1 - p[2] * e**2)
    theory = t**2 * r**4 * e**4 * (np.cos(A) ** 2 + e**2 * np.sin(A) ** 2) / 4
    np.testing.assert_allclose(information[2], [0, 0, theory], atol=1.0e-16, rtol=0)


@pytest.mark.parametrize(
    "y,expected",
    [
        ([[0], [0], [0]], [0]),
        ([[1, 1], [0, 1], [3, 1]], [1.5, 1]),
        ([[1], [2], [1]], [1.5]),
        ([[1], [1 + 2**-52], [1]], [1]),
        ([[0, 0], [2, 0], [1, 2]], [1, 0.75]),
        ([[1, 0], [0, 0], [0, 1]], [0.5, 0.5]),
    ],
)
def test_optimal_centers(y, expected):
    y = np.array(y, dtype=float)
    for shift in range(3):
        mean, center = centers(np.roll(y, shift, axis=0))
        np.testing.assert_allclose(mean, y.mean(0))
        np.testing.assert_allclose(center, expected)
        r = np.mean((y - mean) ** 2)
        np.testing.assert_allclose(
            r, np.mean((y - center) ** 2) - np.mean((center - mean) ** 2), atol=1e-14
        )
