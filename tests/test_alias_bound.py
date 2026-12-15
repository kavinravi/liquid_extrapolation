from itertools import product

import numpy as np
import torch

from aliasing import simulate
from scripts.alias_bound import population


def test_exact_short_horizon_quadrature():
    # The squared error is quadratic in independent amplitudes, so two nodes suffice.
    for h in (1, 4):
        cases = np.array(list(product(range(4), repeat=h)))
        u = torch.tensor((2 * (cases % 2) - 1) / np.sqrt(3))
        mode = torch.tensor(cases // 2)
        for d, extra in [(1.125, 1), (1.5, 1), (65 / 64, 32), (2.0, 1)]:
            a, b = [simulate(u, mode, u * 0 + d, k)[1] for k in (0, extra)]
            floor = (a.double() - b).square().mean().sqrt() / 2
            np.testing.assert_allclose(floor.item(), population(d, extra, h), atol=1e-7)


def test_grid_and_nearby_incompatibility():
    t = np.arange(31, 65) / 32
    np.testing.assert_array_equal(population(t, 32), np.zeros_like(t))
    assert population(1 + 1 / 64, 32) > 0.4
    assert population(1.5) > 0.4 and population(2) == 0
