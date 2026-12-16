import itertools

import numpy as np
import pytest
from mpmath import mp

from scripts import switch_smooth as s


def test_tent_generating_function():
    # A tent at a uniform point has a uniform value.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    z, w = (1 + nodes) / 2, weights / 2
    coords = np.multiply.outer(z, z).ravel()
    q = np.multiply.outer(w, w).ravel()
    y = (1.1 * np.outer(coords, coords)) ** 2
    with mp.workdps(65):
        a, b = s.tents(mp.mpf("1.1") / 36)
        np.testing.assert_allclose(float(a), q @ (np.cosh(y) - 1) @ q, rtol=1e-13)
        np.testing.assert_allclose(float(b), q @ np.sinh(y) @ q, rtol=1e-13)


@pytest.mark.parametrize("d", [2, 3, 4])
def test_exact_sign_sum(d):
    with mp.workdps(90):
        h, n, cells, w, nu, a, b, gap = s.terms(d, 1)
        value = (
            sum(
                mp.binomial(cells, k) * (1 + a + b * (2 * k - cells) / cells) ** n
                for k in range(cells + 1)
            )
            / 2**cells
        )
        assert 1 < value <= mp.exp(n * a + (n * b) ** 2 / (2 * cells))
        # Compute the actual response independently with skew matrix exponentials.
        aff = mp.sqrt(1 - nu**2)

        def step(rate, times):
            v = mp.eye(d)[:, 0]
            for j, t in enumerate(times):
                m = mp.zeros(d)
                for edge in range(j % 2, d - 1, 2):
                    m[edge + 1, edge] = rate if edge == d - 2 else mp.mpf(".5") / h
                    m[edge, edge + 1] = -m[edge + 1, edge]
                v = mp.expm(t * m) * v
            return v

        schedule = ([mp.mpf(h) / (2 * (d - 2))] * (d - 2) if d > 2 else []) + [mp.mpf(h) / 2]
        x, y = step(w, schedule), step(w / aff, schedule)
        y[d - 1] *= aff
        assert mp.almosteq(mp.norm(y - x), gap)
        for times in itertools.product((0.5, 0.75, 1.0), repeat=d - 1):
            x, y = step(w, times), step(w / aff, times)
            u, v = s.tents(nu * y[d - 1])
            y[d - 1] *= aff
            assert (sum(sum(s.tents(z)) for z in x - y) + u) / 32 <= a * (1 + mp.mpf("1e-70"))
            assert v / 32 <= b * (1 + mp.mpf("1e-70"))


def test_high_precision_endpoint():
    for d in (2, 3, 4):
        with mp.workdps(300):
            base = s.terms(d, 160)
        with mp.workdps(420):
            other = s.terms(d, 160)
            for x, y in zip(base[5:], other[5:], strict=True):
                assert abs(x / y - 1) < mp.mpf("1e-80")
