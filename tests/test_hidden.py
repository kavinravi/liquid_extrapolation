import numpy as np
import pytest

from scripts import hidden_test as trial


@pytest.mark.parametrize("n,j", [(16, 1), (16, 16), (128, 9), (2048, 4)])
def test_unannounced_changes(n, j):
    data = trial.sample(31650, n, batch=3)
    d, rows = trial.compare(data, j, 31650)
    assert len(rows) == 55 and np.all(d["cuts"].sum(1) == j)
    np.testing.assert_array_equal(d["out"][:, :, 2], 0)
    if j == 1:
        np.testing.assert_array_equal(d["known"], d["pooled"])
        np.testing.assert_array_equal(d["known_arrival"], d["arrival"])
    for i, cuts in enumerate(d["cuts"]):
        starts = np.flatnonzero(cuts)
        for t in np.unique(np.r_[starts, starts - 1, n - 1, 0, min(n - 1, 1026)]):
            if t < 0:
                continue
            k = np.searchsorted(starts, t, side="right")
            a = starts[k - 1]
            b = starts[k] if k < j else n
            for m, left, right in (
                ("known", a, b),
                ("known_arrival", a, t),
                ("window64", max(0, t - 64), t),
                ("window1024", max(0, t - 1024), t),
                ("pooled", 0, n),
                ("arrival", 0, t),
            ):
                ref = (d["raw"][i, :, left:right] < d["raw"][i, :, t : t + 1]).sum(1)
                np.testing.assert_array_equal(d[m][i, :, t], ref)
    v = data["x"][:, 1].T
    g = data["polarity"][:, :, 2].T * trial.G
    oracle = trial.terminal(np.sqrt(3 / n) * g * v, n)
    np.testing.assert_allclose(d["out"][:, 2, 0], oracle, atol=1e-13)


def test_gain_projection():
    # Exact averaging over independent, unequal and centered two-point gains.
    n = 7
    signs = np.array(np.meshgrid(*[[0, 1]] * n)).reshape(n, -1)
    gains = np.where(signs, -2.0, 1.0)
    weight = np.prod(np.where(signs, 1 / 3, 2 / 3), axis=0)
    coeff = gains * weight / np.sqrt(2)
    np.testing.assert_allclose(coeff @ gains.T / np.sqrt(2), np.eye(n), atol=1e-14)
    x = np.linspace(-0.9, 0.9, n)
    h = np.zeros_like(weight)
    derivatives = []
    a = np.exp(-trial.RATE / n)
    for v, g in zip(x, gains, strict=True):
        h0 = h
        h = np.tanh(g * v / np.sqrt(n) + np.arctanh(a * h0))
        derivatives = [d * a * (1 - h * h) / (1 - (a * h0) ** 2) for d in derivatives] + [1 - h * h]
    jac = coeff @ (gains * derivatives).T / np.sqrt(n)

    def value(z):
        return coeff @ trial.terminal(gains * z[:, None] / np.sqrt(n), n)

    step = 1e-5
    diff = np.column_stack([(value(x + e) - value(x - e)) / (2 * step) for e in step * np.eye(n)])
    np.testing.assert_allclose(jac, diff, atol=2e-10)
    assert np.all(jac.diagonal() > 0)
