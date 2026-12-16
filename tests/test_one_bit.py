from itertools import product

import numpy as np
import pytest

from scripts.one_bit import minimum


@pytest.mark.parametrize("mistakes", [True, False])
@pytest.mark.parametrize("size", [1, 2, 3, 4, 5])
def test_oracle_against_every_decoder(mistakes, size):
    rng = np.random.default_rng(6246)
    x = rng.integers(-2, 3, size=(25, size))
    y = np.vstack([x, -x])
    d = np.array(list(product((-1, 1), repeat=size)))
    cost = (
        (1 - np.sign(y) @ d.T / size) / 2
        if mistakes
        else (np.abs(y).sum(1, keepdims=True) - y @ d.T) / (2 * size)
    )
    oracle = np.minimum(cost[:, :, None], cost[:, None, :]).mean(0).min()
    floor, b = minimum(x, mistakes=mistakes)
    assert floor == pytest.approx(oracle, abs=1e-14)
    i = np.flatnonzero((d == b).all(1)).item()
    j = np.flatnonzero((d == -b).all(1)).item()
    assert np.minimum(cost[:, i], cost[:, j]).mean() == pytest.approx(oracle, abs=1e-14)


def test_independent_requests_and_truth_ties():
    assert minimum([[1, 1], [1, -1]], mistakes=True)[0] == 0.25
    assert (
        minimum([[1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1]], mistakes=True)[0]
        == 0.25
    )
    assert minimum([[0, 0]], mistakes=True)[0] == 0.5
    rng = np.random.default_rng(6335)
    x = rng.normal(size=(100000, 2))
    assert minimum(x, mistakes=False)[0] / np.abs(x).mean() == pytest.approx(
        (1 - 2**-0.5) / 2, abs=0.003
    )
    for bad in ([[np.nan]], [], np.ones((1, 11)), [[]]):
        with pytest.raises(ValueError):
            minimum(bad, mistakes=True)
