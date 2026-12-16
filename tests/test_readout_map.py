import numpy as np
import pytest

import readouts as r
from scripts import readout_map as m
from test_readout_fit import quadrature


def test_translation_signal_and_weak_field():
    v = np.array([0.47, 0.89])
    coef = quadrature((1, 0), np.r_[v, np.zeros(4)], [0.8, 0.1, 0.44, -0.61, 0, 0])
    A, B = m.windows(13, 1 / 32, 8)
    np.testing.assert_allclose(A[0], B[0], atol=1e-13)
    np.testing.assert_allclose(A[0, 0], 1.0, atol=1e-13)
    beta, info = m.field(coef)
    assert info["rank"] == 50
    expected = np.zeros_like(beta)
    expected[2, 2] = v
    np.testing.assert_allclose(beta, expected, atol=1e-12)
    delta, history = m.registration(coef, 16, 1 / 32)
    assert np.min(history[0, :, 3]) > 1e-3 and np.max(history[-1, :, 4]) < 1e-8
    np.testing.assert_allclose(delta, np.broadcast_to(v / 32, delta.shape), atol=1e-9)
    np.testing.assert_allclose(delta, m.microstep(beta, 16, 1 / 32), atol=1e-9)


def test_composition_and_off_grid_clock():
    n = 24
    x = m.sites(n)
    drift, shear, _ = r.system(202, "ripple")
    steps = 64
    tables = []
    for j in (0, 1):
        delta = r.step(x, np.full(len(x), j), np.full(len(x), 2 / steps), drift, shear) - x
        tables.append(m.tables(delta.reshape(n, n, 2), 2, steps))
    maps = np.stack(tables)
    rng = np.random.default_rng(2)
    cmd = rng.integers(0, 2, len(x))
    for on_grid in (True, False):
        t = rng.uniform(0, 2, len(x))
        if on_grid:
            t = np.rint(t * steps / 2) * 2 / steps
        t[:2] = 0.0, 2.0
        expected = r.step(x, cmd, t, drift, shear)
        np.testing.assert_allclose(
            m.advance(x, cmd, t, maps), expected, atol=3e-13 if on_grid else 6e-6, rtol=0
        )
    with pytest.raises(ValueError):
        m.advance(x, cmd, t + 0.01, maps)


def test_zero_step_and_restricted_sensor():
    coef = quadrature(
        (1, 0), np.array([0.47, 0.89, 0.0, 0.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    beta, info = m.field(coef)
    assert info["rank"] == 25
    assert abs(beta[..., 1]).max() < 1e-12
    delta, history = m.registration(coef, 16, 1 / 32)
    assert history[:, :, 3].max() < 1e-12
    assert abs(delta[..., 1]).max() < 1e-12
    zero, trace = m.registration(coef * 0, 16, 1 / 32)
    assert not np.any(zero) and not np.any(trace)
