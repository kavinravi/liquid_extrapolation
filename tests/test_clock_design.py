import numpy as np
import pytest

from scripts.clock_design import costs, design, weights, LINEAR, INTERIOR


@pytest.mark.parametrize("limit", [0.5, 1.0, 3.0, 5.5, 9.3])
@pytest.mark.parametrize("rho", [0.0, 0.001, 0.01, 0.1, 1.0, 20.0])
def test_clock_dual(limit, rho):
    length = 10.0
    x, y, lam = design(length, limit, rho, 65536, 7.0)
    assert 0 <= x < y <= limit
    u, v = weights(length, x, y)
    b, c = costs(length, x, y)
    np.testing.assert_allclose(
        [u + v, x * u + y * v, lam],
        [1, length, 65536 * rho**2 * b / (7 * c)],
        rtol=1e-9,
        atol=1e-10,
    )
    if rho == 0:
        np.testing.assert_allclose([x, y], [0, min(LINEAR, limit)])
    if x > 1e-8 and y < limit - 1e-8:
        assert abs(y - x - INTERIOR) < 1e-8
    slope = (np.exp(y / 2) + np.exp(x / 2)) / (y - x)
    assert slope - lam * (y - x) / 2 >= -np.exp(x / 2) / 2 - 1e-7
    assert slope + lam * (y - x) / 2 >= np.exp(y / 2) / 2 - 1e-7
    t = np.linspace(0, limit, 1025)

    def f(z):
        return -np.exp(x / 2) + slope * (z - x) + lam * (z - x) * (z - y) / 2

    np.testing.assert_allclose(f(length), c + lam * b)
    assert np.all(abs(f(t[t >= x])) <= np.exp(t[t >= x] / 2) + 1e-7)
    if x > 0:
        assert lam >= np.exp(x / 2) / 4
    rng = np.random.default_rng(3121)
    for a, b0 in np.sort(rng.uniform(0, limit, (100, 2)), axis=1):
        bias, sd = costs(length, a, b0)
        assert sd + lam * bias >= c + lam * b - 1e-8


def test_design_constraints():
    for args in (
        (3, 3, 0.1, 12, 3),
        (3, 1, -0.2, 15, 1),
        (3, 1, 0.2, 0, 1),
        (3, 1, 0.2, 15, np.nan),
    ):
        with pytest.raises(ValueError):
            design(*args)
