import numpy as np
import pytest

from scripts import endpoint_rate_check as r


def test_derivative_and_inverse():
    u = np.linspace(0.02, 0.98, 113)
    np.testing.assert_allclose(
        r.derivative(u), (r.bump(u + 1e-6) - r.bump(u - 1e-6)) / 2e-6, rtol=1e-6, atol=1e-10
    )
    np.testing.assert_allclose(r.inverse(u + 0.03 * r.bump(u), 0.03), u, rtol=0, atol=3e-16)


@pytest.mark.parametrize("z", [0.0003, 0.08, 0.64, 0.99, 1.0, 1.4, 3.0])
def test_scaled_information_integrals(z):
    expected = r.direct(z, 8, 0.017)
    got = r.integral(np.array([z]), 0.017, 40)
    np.testing.assert_allclose(got.sum(), expected, rtol=1e-9, atol=5e-13)
    assert expected > 0


def test_two_regimes_meet():
    n = 2**21
    x, _ = r.check(n, n ** (-1 / 7), 48)
    assert np.isclose(x["target"], n ** (-6 / 7))
    assert 0 < x["information"] < 0.5
