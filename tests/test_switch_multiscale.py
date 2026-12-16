from math import prod

import numpy as np
import pytest
from mpmath import mp

from scripts.switch_multiscale import errors, examples, planes


def test_direct_trajectory_and_training_average():
    with mp.workdps(70):
        a, h = mp.mpf(".01"), 1
        p, z, j = planes(a)
        for sign in (1, -1):
            side = (mp.eye(6) + sign * j) / 2
            assert mp.norm(p * side * p.T - mp.eye(2)) < mp.mpf("1e-60")
            assert mp.norm(side * z) <= 1
        b = mp.zeros(6)
        b[1, 0], b[3, 2] = 1, 2
        b -= b.T
        assert mp.norm(b * j - j * b) == 0
        training, test = errors(h, a)
        assert abs(mp.norm(p * mp.expm(b / 2) * z) - test) < mp.mpf("1e-60")
        # Independent 10^5-point tensor rule, propagating the real rotation planes.
        t, w = np.polynomial.legendre.leggauss(10)
        t = np.add.reduce(np.meshgrid(*([0.2 + t / 10] * 5))).ravel()
        w = np.multiply.reduce(np.meshgrid(*([w / 2] * 5))).ravel()
        v = np.tile(np.array(z, float)[:, None], (1, len(t)))
        for k in (1, 2):
            i = 2 * (k - 1)
            v[i : i + 2] = float(z[i]) * np.array([np.cos(k * t), np.sin(k * t)])
        y = np.array(p.tolist(), float) @ v
        assert np.sqrt((y**2).sum(0) @ w) == pytest.approx(float(training), rel=2e-12)


def test_fractional_limits_and_precision():
    rows = list(examples())
    for r in rows:
        assert 0.02 < r["training_ratio"] < 0.3 and 0.001 < r["test_ratio"] < 0.01
    with mp.workdps(210):
        for r in (rows[0], rows[-25], rows[-1]):
            h = r["horizon"]
            a = mp.power(10, mp.mpf(r["half_power"]) / 2) / h**2
            reference = errors(h, a)
            assert tuple(map(float, reference)) == (r["training"], r["test"])


@pytest.mark.parametrize("n", (4, 7, 11, 14))
def test_lanczos_with_large_rates_and_small_consecutive_couplings(n):
    with mp.workdps(165):
        h = mp.mpf(10) ** 16
        for fast in range(n):
            # Nonconsecutive entries saturate the weighted bounds (1).
            edges = [mp.mpf(1) / (i + 2) for i in range(n)]
            edges[fast] = mp.mpf(10) ** 5
            edges[(fast + 1) % n] = mp.mpf("1e-4")
            c = [x / h for x in edges]
            c[(fast + 2) % n] *= 10**4
            b = mp.zeros(n + 2)
            for i in range(n):
                b[i + 1, i] = edges[i]
                for k in range(i + 2, n + 1):
                    b[k, i] = (-1) ** (i + k) * h * prod(c[i:k])
            b[n + 1, n] = 100
            b -= b.T
            old = mp.zeros(n + 2, 1)
            q, last = mp.eye(n + 2)[:, 0], 0
            for i in range(n):
                v = b * q + last * old
                last = mp.norm(v)
                assert abs(last / edges[i] - 1) < mp.mpf("1e-8")
                old, q = q, v / last
                assert mp.norm(q[i + 2 :, :]) < mp.mpf("1e-6")
