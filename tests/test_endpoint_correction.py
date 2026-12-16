import numpy as np

import torus
from scripts import endpoint as e
from scripts.endpoint_convergence import trend
from scripts.endpoint_correction import correction, line_features
from tests.test_endpoint import shear


def test_one_answer_with_nonzero_displacement_and_drift():
    true, _, v = shear(1.21, -0.19, 0.44)
    candidate, _, u = shear(0.79, 0.25, -0.23)
    a, b = e.arguments(true, None, "basic")
    C, _ = e.system(a, b, [1.0, 0.0], 1)
    u[4, 0] -= 1
    v[4, 0] -= 1
    np.testing.assert_allclose(u + correction(true - candidate, u, C, 1), v, atol=3e-15)
    np.testing.assert_array_equal(correction(0 * true, u, C, 1), 0)


def test_trend_matches_exact_time_integrals():
    drift = np.array([0.8, -0.12])
    a, b = e.arguments(trend(2, 7, drift), None, "basic")
    np.testing.assert_allclose(a[0, 2, 2], 1.5 * drift)
    np.testing.assert_allclose(b[0, 2, 2], drift)


def test_drift_linearization_exact_on_shear():
    rng = np.random.default_rng(17243)
    law = torus.system(45991, "shear", "oblique")
    _, c, d, _, _ = law
    x = rng.uniform(size=(561, 2))
    t = 1 + rng.random(len(x))
    f = line_features(x, t, np.array([c, d]), 4)
    y = torus.analytic(x, t, law)
    beta = np.linalg.lstsq(f[:450], y[:450], rcond=None)[0]
    np.testing.assert_allclose(f[450:] @ beta, y[450:], atol=1e-14)
