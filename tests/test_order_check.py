import numpy as np
import pytest
from scipy.linalg import hadamard

from scripts import order_check as oc
from scripts import order_correction as corr


@pytest.mark.parametrize("rate", [0.0, 1.1])
def test_all_hidden_paths_and_direct_walsh(rate):
    n, a = 6, 0.75
    s = oc.cube(n)
    w = hadamard(2**n, dtype=float)
    # Rows index hidden paths and columns index key sequences.
    mass = 0.5 * np.prod((1 + np.exp(-rate / n) * s[1:] * s[:-1]) / 2, axis=0)
    p = mass[:, None] * np.prod(1 + s[:, :, None] * s[:, None, :] * np.tanh(a / np.sqrt(n)), axis=0)
    table, arrays = oc.check(n, a, rate, s, {1: oc.groups(n, 3), 3: oc.groups(n, 5)})
    np.testing.assert_allclose(arrays["density"], p.sum(0), atol=1e-13)
    np.testing.assert_allclose(arrays["y"], s[-1] @ p / p.sum(0), atol=1e-13)
    for k in ("z", "y"):
        np.testing.assert_allclose(oc.walsh(arrays[k]), w @ arrays[k], atol=1e-13)
    for row in table:
        d = row["degree"]
        if rate or row["kind"] == "direct":
            assert 0 < row["block_lower"] <= row["projected"]
            assert 0 < row["global_lower"] <= row["taylor"]
        ix = oc.groups(n, d + 2)
        np.testing.assert_array_equal(
            w[np.bitwise_count(np.arange(2**n)) <= d][:, ix] @ w[-1, : ix.shape[-1]], 0
        )


def test_taylor_coefficients():
    s = oc.cube(7)
    a = 0.004
    data = oc.targets(s, a, 2.5)
    np.testing.assert_allclose(
        data["z"], a * data["linear"] + a**3 * data["cubic"], atol=1e-11, rtol=0
    )
    assert abs(data["z"] - a * data["linear"]).max() > 1e-9


@pytest.mark.parametrize("rate", [0, 1e-5, 0.5, 3.25])
def test_linear_correction_and_triple_residual(rate):
    n = 8
    keys = oc.cube(n)
    corr.verify(n, rate, keys)
    for logit in (True, False):
        np.testing.assert_allclose(
            corr.discrete(65536, rate, logit), corr.integral(rate, logit), rtol=0.0003
        )
    # The conditional projection is still linear with unequal and signed channel scores.
    increments = keys * np.linspace(-0.4, 0.8, n)[:, None]
    u, first, direct, cubic = corr.corrected(increments, rate)
    terms = np.bitwise_count(np.arange(2**n)) == 1
    for truth, expected in ((cubic, first), (cubic - u**3 / 3, direct)):
        projected = oc.walsh(oc.walsh(truth) * terms) / 2**n
        np.testing.assert_allclose(projected, expected, atol=3e-14)
