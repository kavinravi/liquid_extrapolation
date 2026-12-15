import numpy as np

from phase import simulate
from scripts.read_optimization import design, fit, evaluate, point


def test_observations_and_gradient():
    d = design([18122, 18125])
    x, s, y = d["x"], d["s"], d["target"]
    for i, k in enumerate(d["key"]):
        a = np.stack([x[i, :, k], s[i]], 1)
        np.testing.assert_allclose(simulate(a[:, None, :], "spin")[:, 0], y[i], atol=1e-15, rtol=0)
    z = d["initial"]

    def calc(logit):
        p, w, e, h = point(logit, x, s, y, d["lam"][:, None])
        return 0.5 * np.mean(e**2, axis=1), h

    for j, v in enumerate(np.eye(4)):
        ne = (calc(z + 1e-6 * v)[0] - calc(z - 1e-6 * v)[0]) / 2e-6
        np.testing.assert_allclose(calc(z)[1][:, j], ne, rtol=0, atol=2e-10)
    for array in ("x", "s", "test", "test_s", "target"):
        for start in (0, 4):
            for i in (1, 2, 3):
                np.testing.assert_array_equal(d[array][start], d[array][start + i])


def test_descent_and_long_query():
    data = design([17302], n=18, m=8)
    a = fit(data, 128)
    for name, values in fit(design([17302], n=18, m=8), 128).items():
        np.testing.assert_array_equal(values, a[name])
    assert np.all(np.diff(a["loss"], axis=0) < 0)
    assert np.all(np.diff(a["potential"], axis=0) < 0)
    for i in range(4):
        scores, arrays = evaluate(data, a, i)
        assert len(scores) == 9 * 15
        assert arrays["128_read_mse"].shape == (15, 8)
        assert all(s["argmax"] < 1e-6 for s in scores if s["gap"] > 0)
        assert all(s["read"] >= 0 for s in scores)
