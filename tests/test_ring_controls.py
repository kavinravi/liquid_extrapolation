"""The physical controls can use the previous cycle but not the future of this one."""

import numpy as np

from scripts.ring_controls import N, RIDGE, TREES, features


def test_causality_and_geometry():
    rng = np.random.default_rng(521911)
    b = rng.uniform(-1, 1, (2, N))
    dt = rng.uniform(0.0001, 0.001, (2, N))
    a = features(b, dt)
    other = features(-b, dt)
    assert set(a) == set(RIDGE) | {TREES}
    for name in RIDGE:
        np.testing.assert_allclose(a[name], -other[name], rtol=1e-13, atol=1e-13)
    v = a["slope"][..., 11]
    np.testing.assert_allclose(v, (b - np.roll(b, 1, 1)) / dt / 500)
    from scripts.flux_controls import operators

    repeated = np.tile(b, (1, 2))
    steps = np.tile(dt, (1, 2))
    repeated[:, -5:] += 1
    z = operators(0.1 * repeated, steps * 50000)
    np.testing.assert_allclose(a["stop"][:, :-5, 18:30], z[:, N:-5, :12])
    assert not np.array_equal(a["stop"][:, -5:, 18:30], z[:, -5:, :12])
