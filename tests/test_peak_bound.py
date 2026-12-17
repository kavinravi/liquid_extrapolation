from fractions import Fraction

import numpy as np
import pytest
import torch

from scripts.peak_bound import error, liquid, signatures, exhaustive
from stiction.cells import advance


def test_discrete_quantization():
    assert error(130, 64) == Fraction(1, 4 * 129**2)
    assert error(5, 0) == Fraction(1, 8)
    assert error(5, 4) == 0
    assert exhaustive(4, 2) == 256
    assert len(set(signatures([0, 1, 2, 3], 2))) == 3


@pytest.mark.parametrize("r", [1, 4, 16])
def test_held_pulses(r):
    n = 13
    state = torch.zeros(n, dtype=torch.float64)
    v = torch.ones_like(state)
    grid = torch.arange(n, dtype=state.dtype) / (n - 1)
    for stage in range(n - 1, -1, -1):
        x = (grid >= grid[stage]) * grid[stage]
        for _ in range(r):
            for level in (x, 0 * v):
                state = advance(
                    state, 0.25 + 0.5 * level, 2 * v, -0.5 * v, v, "adaptive"
                )
    np.testing.assert_allclose(2 * state.numpy(), liquid(n, r), rtol=1e-12, atol=1e-14)


def test_switching_does_not_accumulate_error():
    rng = np.random.default_rng(611081)
    x = rng.uniform(-1, 1, (421, 70))
    ideal = np.zeros(70)
    state = torch.zeros(70, dtype=torch.float64)
    v = torch.ones_like(state)
    for u in x:
        ideal = np.clip(ideal, u, u + 1)
        state = advance(
            state, 0.25 + 0.5 * torch.from_numpy(u), v * 2, -0.5 * v, v * 13, "adaptive"
        )
        assert np.max(np.abs(state.numpy() * 2 - ideal)) <= np.exp(-6.5)


@pytest.mark.parametrize("d", [1, 4, 8, 16, 64])
def test_indistinguishable_pair(d):
    from scripts.peak_bound import witness, repeats

    grid = Fraction(1, 4 * (d + 1))
    r = repeats(grid)
    delta = float(grid)
    gen = np.random.default_rng(8017 + d)
    for _ in range(120):
        moves = gen.uniform(0, 1, (d + 2, d)) ** 8
        values = gen.random(moves.shape)
        start = gen.random(d)
        j = witness(moves, delta)
        hold = (1 - moves) ** r

        def first(i):
            z = start + moves[i] * (values[i] - start)
            for k in list(reversed(range(j))) + [0] * (d + 1 - j):
                z += (1 - hold[k]) * (values[k] - z)
            return z

        assert np.max(abs(first(j) - first(j - 1))) <= delta + 2e-15
