import numpy as np

from pulses import Piecewise
from scripts.pulse_fit import by_slopes, optimize, response


def test_asymmetric_fit_from_control_inputs():
    slopes = np.array([7.0, 4.0, 5.0, 3.0, 3.2, 4.0, 5.0, 6.0])
    knots = by_slopes(slopes)
    assert knots[4] == 0 and knots[0] != -knots[-1]
    np.testing.assert_allclose(np.diff(knots) * 4, slopes)
    clean = response(Piecewise(knots), 65)
    recovered, stat, history = optimize(clean, 4)
    assert stat["success"] and stat["calls"] == len(history) - 1
    np.testing.assert_allclose(knots, recovered, rtol=0, atol=1e-7)
    np.testing.assert_allclose(history[-1, 8:-1], clean.ravel(), atol=1e-10)
