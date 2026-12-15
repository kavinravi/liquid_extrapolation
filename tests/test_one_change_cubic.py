import numpy as np

from scripts.one_change_cubic import evaluate


def test_cubic_matrix_by_direct_quadrature():
    row, d = evaluate(16, 2, 8, 4)
    t, w = np.polynomial.hermite_e.hermegauss(12)
    ids = np.indices((12,) * 4).reshape(4, -1).T
    weights = (w[ids] / w.sum()).prod(1)
    x = t[ids]
    z = x @ d["w"]

    def likelihood(s, p):
        v = d[s]
        return (np.exp(x @ v.T - 0.5 * np.sum(v * v, 1)) @ d[p].reshape(-1, 4)).reshape(-1, 2, 2)

    M, D = likelihood("v", "pm"), likelihood("u", "pd")
    for key, factor in (("A", 1), ("B", z**3 - 3 * z)):
        result = np.einsum("n,nij,nkl->ikjl", weights * factor, M, D).reshape(4, 4)
        np.testing.assert_allclose(result, d[key], atol=8e-13, rtol=1e-10)
    assert row["limit"] > 0


def test_cubic_coefficient():
    for k, q, b in ((1, 1, 4), (2, 8, 5), (4, 4, 8), (8, 2, 10)):
        row, _ = evaluate(8192, k, q, b)
        assert abs(row["ratio"] - 1) < 0.01
