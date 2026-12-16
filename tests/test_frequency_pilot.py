from fractions import Fraction as F

import numpy as np
import pytest

from scripts import frequency_pilot as fp


def test_weighted_two_mode_certificate():
    # Rational slack in the curvature bounds of notes/frequency_design.md.
    assert F(4, 10) ** 3 < F(".16") ** 3 * 4**2 < F(41, 100) ** 3
    assert F(2, 3) + F("1.386") / F(".76") / (2 * F(22, 7) * F("1.733")) > F(".834")
    assert F(2, 3) + F("1.387") / F(".59") / (2 * F("3.14") * F("1.732")) < F(".884")
    for t, limit in ((F(".41"), F("2.6")), (F(".64"), F("11.1"))):
        assert F("1.387") ** 2 * (t + t * t / 4) / (1 - t) ** 2 < limit
    ratio = F(".166") / F(".834")
    assert F("3.14") ** 2 * (2 - 8 * ratio) > F("3.9")
    assert F("3.14") ** 2 * (F(8, 3) - 4 * ratio) > 18
    x = 2 / 3
    t = (0.4 * 2**x) ** 2
    w = np.arctanh(np.sqrt(t)) / np.sqrt(t) - 1
    b = fp.B * (t / (1 - t) / w - 1)
    a = 2 / 3 + b / (2 * np.pi * np.sqrt(3))
    grid = np.linspace(0, 1, 18001)
    upper = a * fp.information(grid, 1) + (1 - a) * fp.information(grid, 2)
    np.testing.assert_allclose(upper.max(), [fp.information(x, j) for j in (1, 2)], atol=1e-15)
    assert upper.argmax() == 12000
    assert fp.information(x, 3) < 1e-25


def test_fisher_averaged_over_phase_and_recovery():
    p, w = np.polynomial.legendre.leggauss(64)
    u = 0.5 + 0.5 * p
    for z in (0.5, 2 / 3, 0.782):
        base = 0.4 * u * 2**z
        for j in fp.FREQUENCIES:
            total = 0
            for e in np.eye(2) * 1e-6:
                deriv = (fp.response(u, z, j, e) - fp.response(u, z, j, -e)) / 2e-6
                total += 0.25 * (w @ (deriv**2 / (1 - base**2)))
            np.testing.assert_allclose(total, fp.information(z, j), atol=2e-12, rtol=1e-8)


@pytest.mark.parametrize("band", tuple(fp.FREQUENCIES))
def test_likelihood_and_analytic_gradient(band):
    rng = np.random.default_rng(42180)
    h = rng.random(352)
    u = rng.random(352)
    n = rng.integers(3, 50, size=352)
    y = 2 * rng.binomial(n, 0.62) - n
    p = np.array([0.11, -0.06])

    def cost(q):
        m = fp.response(u, h, band, q)
        return 0.5 * q @ q / 0.13**2 - 0.5 * ((n + y) @ np.log(1 + m) + (n - y) @ np.log(1 - m))

    score, grad = fp.objective(p, u, h, n, y, band)
    np.testing.assert_allclose(score, cost(p) - cost(np.zeros(2)), atol=1e-10)
    np.testing.assert_allclose(
        grad, [(cost(p + v) - cost(p - v)) / 2e-6 for v in 1e-6 * np.eye(2)], atol=2e-6
    )
    eta = np.array([0.14, 0.1])
    m = fp.response(u, h, band, eta)
    np.testing.assert_allclose(np.min(m), np.min(abs(m)))
    for t in (1, 0.0, -3.0, 1 / band):
        np.testing.assert_array_equal(fp.response(u, t, band, p), 0.4 * u * 2.0**t)


def test_binned_duration_and_continuous_blind_spot():
    rng = np.random.default_rng(41990)
    x = rng.uniform(-1, 1, (3103, 16))
    y = rng.choice([-1, 1], (4, *x.shape))
    t = fp.design("two_thirds", rng.random((len(x), 1)))
    u, z, n, sums = fp.bins(x, t, y)
    assert n.sum() == x.size and fp.blind(z, 3)
    assert abs(n @ u - abs(x).sum()) < 1e-6
    w, trace, result = fp.fit(u, z, n, sums[1], 3)
    assert len(trace) == 0 and result["off"]
    np.testing.assert_array_equal(w, 0)
    assert fp.select([3.0, 2.0, 5.0])[-2:] == [0, 3]
    assert fp.select([4.0, 4.0, 2.0])[-2:] == [1, 1]
