import numpy as np
import pytest
from scipy.linalg import expm

from scripts.switch_orders import contains, reduced
from scripts.switch_scalar import examples, rotation_pair, return_gap


def test_return_visibility_and_horizon():
    for d in range(2, 10):
        for damped in (False, True):
            for k in range(1, d + int(damped)):
                degree, gap = return_gap(d, k, damped)
                assert degree == 2 * d - k - 1 + damped and gap > 0


def test_interpolation_powers():
    rows = list(examples())
    assert len(rows) == 80
    for r in rows:
        assert r["degree"] == 2 * r["d"] - r["k"]
        assert r["signal"] > 0
        if r["horizon"] == 65536:
            assert r["scaled"] == pytest.approx(r["limit"], rel=2e-11, abs=0)


def test_odd_dimension_weak_pair():
    b, z, p, sign = rotation_pair(4, 2)
    with pytest.raises(ValueError):
        rotation_pair(5, 3)
    outputs = []
    for side in (1, -1):
        sub = sign == side
        a = b[np.ix_(sub, sub)]
        g = z[sub]
        edge = np.zeros((5, 5))
        edge[1:, 0] = g
        edge[0, 1:] = -g
        y = expm(edge * 1e-5)[:, 0]
        outputs.append(side * p[:, sub] @ expm(a * 0.9) @ y[1:])
    leading = p @ expm(b * 0.9) @ z
    np.testing.assert_allclose((outputs[0] - outputs[1]) / 1e-5, leading, rtol=1e-4, atol=1e-11)
    assert np.linalg.norm(leading) > 1e-6


@pytest.mark.parametrize("q,n", [(2, 4), (3, 4), (4, 2), (3, 6)])
def test_reversal_coverage(q, n):
    order = ("ABCD"[:q] * n)[: (q - 1) * n]
    absent = [w for w in reduced("ABCD"[:q], n) if not contains(order, w)]
    assert len(absent) == 1 and contains(order, absent[0][::-1])


@pytest.mark.parametrize("d", [3, 5, 7, 9])
def test_odd_fractional_moments(d):
    # Last two axes are stationary. The involution splits the two physical systems.
    m = d - 1
    x = np.linspace(1, 4, m)
    der = (x[:, None] - x + np.eye(m)).prod(1)
    s = -1 / x.prod()
    b = np.zeros((2 * d, 2 * d))
    b[1 : 2 * m : 2, : 2 * m : 2] = np.diag(np.sqrt(x))
    b -= b.T.copy()
    for k in range(2, d):
        n = 2 * d - k
        for alpha in (0.01, 0.001, 0.0001):
            c = np.sqrt(1 - alpha**2)
            j = np.diag(np.r_[np.repeat(np.sign(der), 2), -alpha, alpha])
            j[-2, -1] = j[-1, -2] = c
            np.testing.assert_allclose(j @ j, np.eye(2 * d), atol=1e-14)
            np.testing.assert_array_equal(j @ b, b @ j)
            r = 1 / (x * np.sqrt(np.abs(der) * (x ** (m - k) - alpha * s / x)))
            z = np.eye(2 * d)[-1]
            z[: 2 * m : 2] = alpha * r
            w = np.zeros((k + 1, 2 * d))
            w[0, -2] = 1
            w[1, -1] = -alpha * s
            for i in range(k):
                w[1 + i, i % 2 : 2 * m : 2] = x ** (i / 2 - 1) / (r * der)
            w[0] += np.sqrt(alpha) * w[-1]
            w[1] += c * s * np.sqrt(alpha) * w[-1]
            w = w[:-1]
            q = np.linalg.qr(w.T)[0]
            np.testing.assert_allclose(q.T @ j @ q, 0, atol=2e-11)
            v = z
            for _ in range(n - 1):
                np.testing.assert_allclose(w @ v, 0, atol=alpha * 1e-8)
                v = b @ v
            assert abs(w[0] @ v) == pytest.approx(alpha**1.5, rel=1e-7)
            assert abs(w[-1] @ (b @ v)) == pytest.approx(alpha, rel=1e-7)
