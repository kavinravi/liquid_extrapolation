"""Verify the exact indistinguishability example against the physical simulator."""

from itertools import product

import numpy as np

from plants import advance
from scripts.return_witness import LEFT, MASS, RIGHT, SCALE, proof


def simulate(panel, m, u, dt):
    weights, a, b, c = np.transpose(panel)
    y = z = np.zeros((*u.shape[1:], len(panel)))
    obs = []
    for mode, step, h in zip(m, u, dt, strict=True):
        first = np.where(mode[..., None], b, a) / 5
        y, z = advance(
            "lag", y, z, step[..., None], mode[..., None], h[..., None], first, c / 5
        )
        obs.append(np.where(c, y, z) @ weights / MASS)
    return np.asarray(obs)


def test_pair_at_three_holds():
    result = proof()
    for key, bounds in result["runs"].items():
        m = np.array([int(c) for c in key])
        for panel, (low, high) in zip((LEFT, RIGHT), bounds, strict=True):
            val = simulate(panel, m, np.ones(3), np.full(3, 0.325))[-1]
            assert low / SCALE <= val <= high / SCALE


def test_any_levels_no_return():
    rng = np.random.default_rng(277501)
    cases = np.array(list(product((0, 1), range(21))))
    m = (np.arange(20)[:, None] >= cases[:, 1]) ^ cases[:, 0]
    m = np.repeat(m, 64, axis=1)
    u = rng.uniform(-1, 1, m.shape)
    dt = rng.uniform(0, 1, m.shape)
    np.testing.assert_allclose(
        simulate(LEFT, m, u, dt), simulate(RIGHT, m, u, dt), atol=2e-15, rtol=0
    )
