import numpy as np
import pytest

from evidence import generate, posterior, SYSTEMS
from scripts.sign_moments import estimate, reference


@pytest.mark.parametrize("system", SYSTEMS)
def test_moment_recovery_and_filter(system):
    k, g = SYSTEMS[system]
    x, theta, _, _ = generate(system, 15, 8192, "train")
    for separate in (True, False):
        values = estimate(x, theta, separate)
        np.testing.assert_allclose(values[:, 0], g, atol=0.08, rtol=0)
        np.testing.assert_allclose(values[:, 1], k, atol=0.18, rtol=0)
    coeff = np.array([g, [k] * 4]).T
    x = generate(system, 6, 24, "weak")[0]
    np.testing.assert_allclose(
        reference(x, coeff, "feedback")[..., 0], posterior(x, k, g), rtol=1e-13, atol=1e-13
    )
    if k == 0:
        np.testing.assert_allclose(
            reference(x, coeff, "sum"), reference(x, coeff, "feedback"), atol=1e-13
        )
        np.testing.assert_allclose(
            reference(x, coeff, "sum"), reference(x, coeff, "linear"), atol=1e-13
        )


def test_no_rate_estimate():
    x, y, _, _ = generate("array", 44, 16, "train")
    y[:, ::2] = 1
    y[:, 1::2] = -1
    with pytest.raises(ValueError, match="Flip rate"):
        estimate(x, y, False)
