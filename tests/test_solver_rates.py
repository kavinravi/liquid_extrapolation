import numpy as np
import pytest

from scripts import solver_rates as sr


def analytic(k, j, a):
    g = 2 * np.pi * j / k
    freq = g * (np.arange(k) + 0.5)
    diff = g * np.arange(1, k)

    def integral(h):
        z = freq * h
        u = diff * h
        n = 2 * g * ((np.sin(z) - z * np.cos(z)) / freq**2).sum()
        d = g**2 * (
            k * h**3 / 3
            + 2
            * ((k - np.arange(1, k)) * (np.sin(u) * (u**2 - 2) + 2 * u * np.cos(u)) / diff**3).sum()
        )
        return np.array([n, d])

    result = (integral(1 + a) - integral(1)) / (2 * a)
    if not j % k:
        result[1] += 0.5 * (2 * np.pi * j) ** 2
    return result


@pytest.mark.parametrize("k,j", [(12, 1), (24, 32), (48, 48), (12, 25), (96, 127), (192, 384)])
def test_regression_and_quadrature(k, j):
    for a in sr.SPREADS:
        np.testing.assert_allclose(
            sr.moments(k, j, a)[3:], analytic(k, j, a), rtol=2e-10, atol=3e-10
        )
    for a, b in zip(sr.scores(k, j), sr.scores(k, j, 32), strict=True):
        keys = (
            "coef",
            "mean_mse",
            "half_mse",
            "quarters_mse",
            "id_mse",
            "velocity_mse",
            "defect_half",
            "defect_quarters",
        )
        np.testing.assert_allclose(
            [a[m] for m in keys], [b[m] for m in keys], rtol=1e-9, atol=1e-15
        )
        if a["method"] == "averaged":
            assert all(a[m] == 0 for m in keys[1:6])


def test_direct_phase_and_quadrature():
    k, j = 12, 16
    rng = np.random.default_rng(44990)
    starts = rng.random(51)
    times = np.r_[0.75, 1.0, 0.75 + 1e-10, rng.random(48) * 3]
    target, estimate = sr.wave(k, j, times)
    p = 2 * np.pi * j
    z = np.exp(1j * p * starts)
    direct = (
        p
        * times
        * np.cos(p * (starts[:, None] + times[:, None] * (np.arange(k) + 0.5) / k)).mean(-1)
    )
    np.testing.assert_allclose(direct, (z * estimate).imag, atol=2e-11, rtol=2e-13)
    np.testing.assert_allclose(
        np.sin(p * (starts + times)) - np.sin(p * starts), (z * target).imag, atol=1e-13
    )
    assert target[0] == 0 and estimate[0] == -2j * np.pi * k
    # Independent direct quadrature of the composition difference.
    h, w = np.polynomial.legendre.leggauss(192)
    r = 2.25 * (h + 1) / 2

    def total(x):
        return 1j * p * x * np.mean(np.exp(1j * p * x[:, None] * (np.arange(k) + 0.5) / k), axis=1)

    c = 2.25 / 2 * (w @ abs(total(r + 0.75) - total(r) - estimate[0]) ** 2)
    assert sr.defect(k, j, 0.75) == pytest.approx(c, rel=1e-11)


def test_narrow_spread_and_known_cancellation():
    for k in (12, 48, 192):
        values = {(r["spread"], r["method"]): r for r in sr.scores(k, 4 * k // 3)}
        bad = values[0.25, "midpoint"]
        assert bad["coef"] < 0 and bad["quarters_mse"] > 0
        assert values[0.25, "adaptive"]["quarters_mse"] == 0
        for key in ((0.25, "defect"), (1.0, "midpoint")):
            assert values[key]["quarters_mse"] < bad["quarters_mse"]
