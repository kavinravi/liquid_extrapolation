import numpy as np

from scripts.array_response import compare, kernel


def test_ridge_centering_matches_primal():
    rng = np.random.default_rng(88)
    x = rng.normal(size=(23, 4))
    v = rng.normal(size=(14, 4))
    y = rng.normal(size=(23, 5))
    for k in ("linear", "quadratic", "radial"):
        a, b = kernel(x, v, k)
        np.testing.assert_allclose(a.sum(0), 0, atol=1e-12)
        np.testing.assert_allclose(b.sum(1), 0, atol=1e-12)
        if k == "radial":
            continue
        u, z = x, v
        if k == "quadratic":
            i, j = np.triu_indices(4)
            u = np.column_stack([x, x[:, i] * x[:, j]])
            z = np.column_stack([v, v[:, i] * v[:, j]])
        lam = 0.07 * np.mean((u * u).sum(1))
        z = z - u.mean(0)
        u = u - u.mean(0)
        ref = z @ np.linalg.solve(u.T @ u + lam * np.eye(u.shape[1]), u.T @ y)
        np.testing.assert_allclose(
            b @ np.linalg.solve(a + 0.07 * np.eye(len(x)), y), ref, atol=1e-10
        )


def test_future_signals_invisible_to_fit_and_selection():
    rng = np.random.default_rng(990)
    y = rng.normal(size=(53, 97, 16))
    u = rng.normal(size=(53, 2, 2))

    def apply(test):
        return compare("data", (25, 12, 16), (y, u, None), test)

    valid, _ = apply(False)
    original, p = apply(True)
    y[37:, 1:] += 500
    after, q = apply(True)
    assert valid == apply(False)[0]
    assert [r["selected"] for r in original] == [r["selected"] for r in after]
    assert len(valid) == 20 and sum(r["selected"] for r in valid) == 1
    for k in p:
        assert np.array_equal(p[k], q[k])
    assert after[0]["test"] > 400 > original[0]["test"]
