import numpy as np
import pytest

from interference import calibration, simulate
from exchange import samples
from scripts.interference_depth import alternatives


@pytest.mark.parametrize("split", ("blind", "cross", "random", "arbitrary"))
def test_paired_replay(split):
    rng = np.random.default_rng(21234)
    if split == "arbitrary":
        x = samples(rng, 16, 13, 0.12, 0.48)
        x[:, 0, :2] /= np.pi / 2
    else:
        x = calibration(rng, 16, split)
    coef = np.array([0.62, -0.5, 0.55])
    rates = np.broadcast_to(coef, (*x.shape[:2], 3))
    expected = simulate(x, (coef, 0))[0]
    y = dict(alternatives(x, rates, x.shape[1]))
    np.testing.assert_allclose(y["full"], expected, atol=1.0e-11, rtol=0)
    for m in ("cache", "scan"):
        np.testing.assert_allclose(y[m + str(x.shape[1])], y["full"], rtol=0, atol=1.0e-13)
        error = np.max(abs(y[m + "2"] - expected))
        assert (error < 1.0e-11) == (split != "arbitrary")
    assert (np.max(abs(y["signed"] - expected)) < 1.0e-11) == (split != "arbitrary")
