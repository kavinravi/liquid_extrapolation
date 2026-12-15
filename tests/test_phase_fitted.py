import numpy as np
import pytest

from interference import calibration, simulate, parameters
from scripts.phase_fitted import design, sensor, least, commands, forecasts, SCALES


@pytest.mark.parametrize("which", ["blind", "cross"])
@pytest.mark.parametrize("k", [4, 6, 24])
def test_known_pulse_fit(which, k):
    x = calibration(np.random.default_rng(200), 512, which, k)
    beta, bend = parameters("soft", 110)
    features = design(x)
    for curve in (bend, 0):
        y, jac = sensor(features, beta, curve)
        np.testing.assert_allclose(y, simulate(x, (beta, curve))[0][:, -1], atol=1e-13, rtol=0)
        for i, h in enumerate(np.eye(3) * 1e-5):
            diff = sensor(features, beta + h, curve)[0] - sensor(features, beta - h, curve)[0]
            np.testing.assert_allclose(diff / 2e-5, jac[:, i], atol=2e-11, rtol=0)
    pred, trace = least(features, y)
    if which == "blind":
        beta[0] = 0
    np.testing.assert_allclose(pred, beta, rtol=0, atol=1e-9)
    assert trace[-1, 3] < 1e-11


def test_command_fidelity():
    v = []
    b = parameters("mix", 321)[0]
    for label, x, ns in commands():
        v.append(np.cos(x[..., 5] * np.pi / 2) / float(label))
        x = x[:13, : ns[1]]
        results = forecasts(x, {"trained": b})
        np.testing.assert_allclose(
            results["trained_full"], simulate(x, (b, 0))[0], atol=1e-11, rtol=0
        )
        if label == str(SCALES[0]):
            assert np.linalg.norm(
                results["trained_cubic"] - results["trained_full"]
            ) < np.linalg.norm(results["quadratic"] - results["trained_full"])
    assert len(v) == 7 and np.min(v) > 0.5 and np.max(v) < 1
    np.testing.assert_allclose(np.diff(v, axis=0), 0, atol=1e-13)
