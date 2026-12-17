from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest
import torch

from scripts.rate_floor import differences, sharp, quartet, motion
from stiction.cells import advance


@pytest.mark.parametrize(
    "q,z", list(product([1, 3, 15], [F(1, 2), F(3, 4), F(15, 16)]))
)
def test_held_update(q, z):
    k = torch.arange(34, dtype=torch.float64)
    one = torch.ones_like(k)
    nu = -np.log(float(z))
    # Center 1+1/q puts the moving boundary at 1 for a unit initial gap.
    y = advance(0 * one, one * (1 + 1 / q), nu * q * one, -nu * one, k, "adaptive")
    f = [motion(i, z, q) for i in range(len(k))]
    np.testing.assert_allclose(y, [float(x) for x in f], rtol=1e-13, atol=1e-14)
    for d in (1, 2, 3, 4):
        e, fit, p = sharp(f[: 2 * d + 2])
        nodes = np.roots(list(map(float, p[::-1])))
        assert np.isreal(nodes).all() and ((0 < nodes) & (nodes < 1)).all()
        v = np.array(list(map(float, differences(fit))))
        matrix = nodes[None, :] ** np.arange(len(v))[:, None]
        weights = np.linalg.solve(matrix[:d], v[:d])
        assert min(weights) > 0
        np.testing.assert_allclose(matrix @ weights, v, atol=1e-11, rtol=1e-8)
        assert min(e, 1 - e) > 0


def test_all_single_directions():
    y = [motion(k, F(3, 4), 3) for k in range(4)]
    for values in [y, [3 - v for v in y]]:
        e, fit, p = sharp(values)
        a, b, c = map(abs, differences(values))
        assert e == (a * c - b * b) / (2 * (a + c + 2 * b))
        assert -p[0] == (b + c) / (a + b)
        assert max(abs(v - z) for v, z in zip(fit, values, strict=True)) == e
        for k in range(201):
            q = F(k, 200)
            assert a * q * q - 2 * b * q + c >= 2 * e * (1 + q) ** 2


@pytest.mark.parametrize("i,j", [(2, 3), (2, 9), (4, 64), (7, 138)])
def test_quartet_alternation(i, j):
    for scale in (-1, 1):
        q = F(6, 7)
        e = F(1, 25)
        times = (0, 1, i, j)
        y = [scale * (3 - 2 * q**t - e * (-1) ** k) for k, t in enumerate(times)]
        a, b = quartet(y, i, j)
        assert a <= e <= b and b - a < F(1, 10**12)
        exact = [scale * (3 - 2 * q**t) for t in times]
        assert quartet(exact, i, j)[0] == 0


def test_rank_shortfall_and_bad_grids():
    with pytest.raises(ValueError):
        sharp([1, 2, 3, 4])
    with pytest.raises(ValueError):
        sharp([1, 2, 3])
    for y, i, j in [([1, 1, 1, 1], 2, 4), ([0, 1, 2, 3], 1, 4), ([0, 1, 2, 3], 2, 3)]:
        with pytest.raises(ValueError):
            quartet(y, i, j)
