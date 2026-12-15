import numpy as np
import pytest

from scripts.calibration_design import (
    decode,
    design,
    information,
    moment_bounds,
    objective,
    quadratic,
)


@pytest.mark.parametrize("r", [1, 2, 3, 4, 5])
def test_polynomial_bounds(r):
    x, p = design(r)
    clean = 4.0 ** (1 - r)
    assert information(x, p, 0) == pytest.approx(clean)
    for s in (0.25, 1.0, 4.0, 16.0):
        value = information(x, p, s)
        a, b, c = moment_bounds(x, p, s)
        assert a == pytest.approx(clean) and b <= value * (1 + 1e-7) and value <= a
        if s == 16:
            assert abs(value / c - 1) < 0.02


@pytest.mark.parametrize("r,s", [(2, 0.125), (3, 0.5), (4, 1.5)])
def test_gradient(r, s):
    t = np.random.default_rng(13).normal(0, 0.27, 2 * r - 1)
    x, p = decode(t)
    assert x[0] == -1 and x[-1] == 1 and np.all(np.diff(x) > 0)
    assert p.sum() == pytest.approx(1)
    _, g = objective(t, s)
    numeric = [
        (objective(t + e, s)[0] - objective(t - e, s)[0]) / 2e-5 for e in 1e-5 * np.eye(len(t))
    ]
    np.testing.assert_allclose(g, numeric, rtol=1e-5, atol=2e-7)


@pytest.mark.parametrize("s", [0.125, 0.5, 1, 4, 16])
def test_quadratic_search(s):
    p, v, g = quadratic(s, 36)
    assert 1 / 3 < p < 0.5 and g < 0
    x, _ = design(2)
    assert information(x, np.array([p / 2, 1 - p, p / 2]), s) == pytest.approx(v, rel=1e-10)
