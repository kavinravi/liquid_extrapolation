from itertools import product

import numpy as np
import pytest

from scripts import early_affine as a


def brute(points, y):
    # On the 5 by 5 integer grid each bounding normal has coordinates <=4.
    # Adding adjacent normals gives an interior one with coordinates <=8.
    normals = np.array(list(product(range(-8, 9), repeat=2)))
    scores = points @ normals.T
    # Every threshold region is attained by a half-integer.
    return min(
        int(((scores > cut) != (y > 0)[:, None]).sum(0).min())
        for cut in np.arange(-32.5, 33, 1)
    )


def test_integer_grid_and_affine_bias():
    rng = np.random.default_rng(88891)
    for i in range(22):
        points = rng.integers(-2, 3, (17, 2))
        if i < 3:
            points[:, i % 2] = i
        y = rng.choice([-1, 1], len(points))
        expected = brute(points, y)
        for scale in (1, 0.0625):
            x = (points * scale).astype("f")
            err, coef = a.optimum(x, y)
            assert a.witness(x, y, coef) == err == expected
    x = np.array([[1.0, 0], [2.0, 0], [3.0, 0]])
    y = np.array([-1, -1, 1])
    assert a.optimum(x, y)[0] == 0 < a.linear_minimum(x, y)


def test_opposite_repeated_and_simultaneous_crossings():
    x = np.array([[0.0, 0], [0, 0], [1, 1], [-1, -1], [1, 1], [-1, -1]])
    assert a.optimum(x, np.array([1, -1, 1, -1, -1, 1]))[0] == 3
    assert a.optimum(x, np.ones(len(x)))[0] == 0
    r = 2**28
    dx = np.array([-r, -r + 1, r])
    dy = np.array([r + 1, r, -r - 1])
    assert len(set(-dx / dy)) == 1
    order, ends = a.cuts(dx, dy)
    assert order[0] == 1 and ends.tolist() == [True, False, True]


def test_measurement_validation_and_integer_grid_bounds():
    with pytest.raises(ValueError, match="Invalid"):
        a.optimum(np.ones((2, 2)), np.array([0, 1]))
    with pytest.raises(ValueError, match="exact grid"):
        a.optimum(np.array([[1.0e-30, 1.0], [1.0, 0.0]]), np.array([1, 1]))
    with pytest.raises(ValueError, match="Ambiguous"):
        a.witness(np.array([[1.0, 0.0]]), np.ones(1), (0, 0, 0))
