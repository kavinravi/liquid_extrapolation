from math import comb

import numpy as np
import pytest
from scipy.special import jv, roots_legendre

from scripts import mixing_orders as o


@pytest.mark.parametrize("A", [0.75, 3.0])
def test_marked_signed_walk(A):
    r = 4
    a = np.arange(-r, r + 1)
    grid = np.abs(a[:, None]), np.abs(a)
    # Independent quadrature over the control radius, with explicit signed frequencies.
    x, weights = roots_legendre(80)
    z = A * (1 + x) / 2
    weights = 2 * weights * (z / A) * (1 - (z / A) ** 2)
    modes = a[:, None] * z
    rad = jv(a[None, None, :, None] - a[None, :, None, None], modes[:, None, None]) ** 2
    shifts = rad @ weights
    phi = jv(0, modes) @ weights
    D = ((phi + phi[:, None]) / 2) ** 2
    p = o.w.start(r)[grid][None]

    def check(t, states, lost):
        nonlocal p
        q = np.einsum("mij,ijk->mik", p, shifts)
        q = (q + q.swapaxes(1, 2)) / 2
        np.testing.assert_allclose(lost[:, 0], (p - q).sum((1, 2)), atol=2e-14)
        blind = p * D
        p = np.zeros((t + 1, len(a), len(a)))
        p[:-1] = q - blind
        p[1:] += blind
        np.testing.assert_allclose(states, p[:, r:, r:], atol=3e-15)

    for stats, m, lost, rho in o.marked(r, A, 11, check):
        np.testing.assert_allclose(m, p.sum((1, 2)), atol=2e-14)
        assert stats["clipped"] < 1e-12
        assert rho == pytest.approx(D[r, r + 1])


def test_censored_exits_contain_untruncated_cdf():
    a = o.marked(2, 3.0, 18)
    b = o.marked(48, 3.0, 18, extra=1.25)
    for small, large in zip(a, b, strict=True):
        t = small[0]["t"]
        lo, hi = o.bounds(*small[1:], small[0]["alias"])
        low, high = o.bounds(*large[1:], large[0]["alias"])
        assert np.all(low <= hi + 1e-12)
        assert np.all(lo <= high + 1e-12)
        assert np.all(np.diff(hi) >= -1e-13)
        assert hi[0] == pytest.approx(small[-1] ** t, abs=2e-13)
        assert hi[-1] == pytest.approx(1)
        if t == 4:
            assert lo[0] == pytest.approx(0.06910365, abs=1e-8)
            assert hi[1] < 0.22


def test_missing_count_upper_uses_binomial_tail():
    t = 6
    lost = np.zeros((t, t + 1, 4))
    lost[0, 0] = 1
    rho = 0.4
    p = np.zeros(t + 1)
    # Force one initial mark, then a coin on all later tokens.
    p[t] = rho**t
    lost *= 1 - p[t]
    # The all-missed invariant is independent of the mass after this artificial exit.
    expected = np.array([comb(t - 1, j) * (1 - rho) ** j * rho ** (t - 1 - j) for j in range(t)])
    lo, hi = o.bounds(p, lost, rho, 0)
    np.testing.assert_allclose(hi[1:], p[t] + (1 - p[t]) * expected.cumsum(), atol=1e-13)
    assert lo[-1] == pytest.approx(1)
