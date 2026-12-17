"""Independent voltage integration and isolation of the anonymous calibration set."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from capacitance.data import PROBES, pulses
from scripts.varactor import TIMES, PANEL, features, simulate, law


@pytest.fixture
def sample():
    p = np.array(
        [
            [12.0, 5.0, 1.0, 0.5],
            [70.0, 65.0, 26.0, 4.0],
            [3.0, 0.65, 0.7, 0.12],
            [5.0, 1.0, 0.0, 0.1],
        ]
    )
    return p, *simulate(p)


def test_generator(sample):
    p, obs, y = sample
    assert np.all((y >= 0) & (y <= 1))
    assert np.allclose(y[-1, 0], -np.expm1(-TIMES.astype(float) / 0.51), atol=2e-10)
    assert np.allclose(y[-1, 1], np.exp(-TIMES.astype(float) / 0.51), atol=2e-10)
    for r, c, ref in zip(p, obs[0], y, strict=True):
        for src, v in enumerate(ref):

            def dv(t, state):
                return ((1 - src) - state) / law(state, r)

            res = solve_ivp(
                dv,
                (0, float(TIMES[-1])),
                [src],
                t_eval=TIMES.astype(float),
                method="DOP853",
                rtol=1e-11,
                atol=1e-13,
            )
            assert res.success
            np.testing.assert_allclose(res.y[0], v, rtol=2e-9, atol=1e-10)
        for u, h, end, _, _, t in c.astype(float):

            def step(t, state):
                return (u - state) / law(state, r)

            v = solve_ivp(step, (0, t), [h], rtol=1e-11, atol=1e-13)
            assert v.success
            assert np.float32(v.y[0, -1]) == end


def test_no_extra_fields(sample):
    p, obs, y = sample
    assert obs.shape == (2, len(p), PROBES, 6) and len(TIMES) == 106
    same = np.delete(obs, (2, 3), axis=-1)
    assert (same == same[0, :1]).all()
    assert np.allclose(
        obs[1, ..., 2] * 1023, np.round(obs[1, ..., 2] * 1023), atol=1.0e-5
    )
    assert (np.abs(obs[0, ..., 2] - obs[1, ..., 2]) <= 0.5 / 1023 + 1e-7).all()
    a = features(obs[0]).reshape(len(p), 2, -1, PROBES + 1, 6)
    assert (a[:, :, :, :PROBES] == obs[0, :, None, None]).all()
    assert (a[:, :, :, -1] == a[0:1, :, :, -1]).all()
    np.testing.assert_array_equal(a[0][:, PANEL, -1].reshape(8, 1, 6), pulses(1))
    with pytest.raises(ValueError):
        features(obs[0].astype(float))
