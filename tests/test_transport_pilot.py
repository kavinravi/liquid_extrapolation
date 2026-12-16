import numpy as np
import pytest

from scripts import transport_pilot as tp


def test_physical_coordinate_identity_and_alignment():
    x = tp.GRID[1:]
    params, _ = tp.settings(40990)
    zero = tp.laws(x, 0.0, params)
    upper = tp.laws(x, 1.0, params)
    np.testing.assert_array_equal(zero[1], zero[2])
    np.testing.assert_array_equal(upper[1, x > 0.005], upper[2, x > 0.005])
    assert abs(tp.laws(x, 0.5, params)[1] - np.sqrt(2) * 0.4 * x).max() > 0.005
    for z in (-4.0, -1.5, 0.0, 0.5, 1.0):
        p = tp.laws(x, z, params)
        assert np.min(np.diff(p, axis=1)) > 0
        np.testing.assert_allclose(tp.laws(-x, z, params), -p, rtol=0, atol=1e-14)
    # Use the smooth law independently of any fit. Both integrated ratios recover g'/g/d.
    z, w = np.polynomial.legendre.leggauss(80)
    z = (1 + z)[:, None] / 2
    w = w / 2
    eta, b, k, *_, p, _, _ = params
    x = x[4::49]
    g = x * (1 + eta * x * x) + b * (x - np.sin(k * x) / k)
    dg = 1 + 3 * eta * x * x + b * (1 - np.cos(k * x))
    expected = dg / g / (tp.D * p)

    def m(t):
        return tp.laws(np.broadcast_to(t, (len(z), len(t))), z, params)[0]

    h = 1e-6
    dm = (m(x + h) - m(x - h)) / (2 * h)
    end = tp.laws(x, 1.0, params)[0] - tp.laws(x, 0.0, params)[0]
    np.testing.assert_allclose(w @ dm / end, expected, rtol=1e-8)
    a = w @ (6 * z * (1 - z) * dm)
    denominator = w @ ((12 * z - 6) * m(x))
    np.testing.assert_allclose(a / denominator, expected, rtol=1e-8)


@pytest.mark.parametrize("p", (0.44, 0.5, 0.56))
def test_transport_log_clock_and_composition(p):
    x = tp.GRID
    q = np.array([1.0, 1.5, 2.0, 3.5, 4.0])
    base = 0.4 * x
    high = 4**p * base
    middle = 2**p * base
    avg = (high - base) / (tp.D * p)
    exact = base * 4 ** (-p * q[:, None])
    for mid in (None, middle):
        np.testing.assert_allclose(tp.composition(base, high, q, mid), exact, atol=1e-13, rtol=0)
    for shrink in (0.0, 0.5):
        rate = tp.D / ((1 - shrink) / p + shrink / 0.5)
        target = base * np.exp(-q[:, None] * rate)
        np.testing.assert_allclose(
            tp.transport(base, avg, high - base, q, shrink), target, atol=2e-13, rtol=0
        )
    bad = high - base
    bad[3] = 0
    with pytest.raises(ValueError):
        tp.transport(base, avg, bad, q, 0)


def test_noiseless_response_fits():
    x = np.linspace(-1, 1, 5892)
    y = np.array([0.4, 0.66, 0.78])[:, None] * x
    curves, par = tp.regress(x, y)
    for fitted in curves:
        np.testing.assert_allclose(
            fitted, np.array([0.4, 0.66, 0.78])[:, None] * tp.GRID, atol=1e-12
        )
    np.testing.assert_allclose(par["slope"], [0.4, 0.66, 0.78], atol=1e-12)
    table = tp.estimates("middle", [curves[:, j] for j in range(3)], par["slope"])
    assert len(table) == 16
    for prefix in tp.BASES:
        np.testing.assert_array_equal(
            table[prefix + "_steps"][[0, 4, 6, 8]], table[prefix + "_middle"][[0, 4, 6, 8]]
        )
