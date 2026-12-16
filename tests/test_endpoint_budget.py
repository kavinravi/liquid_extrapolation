import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts import endpoint_budget as b


def test_new_fields_and_fixed_points():
    x = np.arange(17) / 17
    for field in b.FIELDS:
        f, params = b.system(952, 10, field)
        z = x + f(x, 0.6)
        np.testing.assert_allclose(z + f(z, 0.7), x + f(x, 1.3), atol=2e-13, rtol=0)
        np.testing.assert_allclose(f(x, 0.2), f(x - 2, 0.2), atol=1e-13, rtol=0)
        if field == "equilibrium":
            a, v = params
            ans = solve_ivp(
                lambda t, r: v * np.sin(2 * np.pi * (r - a)) / (2 * np.pi),
                (0, 1.2),
                x,
                method="DOP853",
                rtol=1e-12,
                atol=1e-13,
            )
            np.testing.assert_allclose(ans.y[:, -1], x + f(x, 1.2), rtol=0, atol=1e-12)


def test_small_and_full_step_rollout_agree_with_periodic_interpolation():
    pytest.importorskip("numba")
    d = np.stack(
        [0.1 + 0.04 * np.sin(b.p.START * 2 * np.pi), -0.5 + 0.02 * np.cos(b.p.START * 4 * np.pi)]
    )
    x = np.array([0.32, 0.61, 0.72])
    r = np.array([1.123, 1.25, 2.0])
    for t in (0.5, 1 / 128):
        pred = b.compiled_rollout()(d, x, r, t)
        for i, m in enumerate(d):
            for j, z in enumerate(x):
                count = int(r[j] / t)
                for _ in range(count):
                    z += np.interp(z, b.p.START, m, period=1)
                z += (r[j] / t - count) * np.interp(z, b.p.START, m, period=1)
                assert pred[i, j] == pytest.approx(z - x[j], abs=1e-11)


def test_same_heldout_scores_as_independent_block_implementation():
    rng = np.random.default_rng(344)
    x = rng.random(32768)
    r = 1 + rng.random(len(x))
    y = r * 0.2 + rng.normal(size=len(x)) * 0.04
    d = np.stack([0.05 + 0.01 * np.sin(2 * np.pi * (b.p.START + i / 10)) for i in range(10)])
    d[b.DRIFT] = 0.05
    (j, k), a = b.comparison(d, x, r, y, 0.2, 0.25)
    u = b.tour.compare(d, x, r, y, 0.2, 0.25)
    np.testing.assert_allclose(u["values"][-1, 0], a["values"], atol=1e-15)
    assert j == u["choice"][-1, 0]
    v, w = b.comparison(d, x, r, 0.2 * r, 0.2, 0.25)
    assert tuple(v) == (b.DRIFT, b.DRIFT)
    np.testing.assert_allclose(w["se"], 0, atol=1e-16)
