import numpy as np
import pytest
import torch

import attitude
from attitude.models import Motion
from harness import TASKS
from scripts import broad_reference as br


def synthetic():
    rng = np.random.default_rng(48309)
    x = rng.normal(size=(80, 16, 8))
    x[:, 0, :3] /= np.linalg.norm(x[:, 0, :3], axis=1, keepdims=True)
    x[:, 1:, :3] = 0
    x[..., 6] = 0
    x[:, -1, 6] = 1
    x[..., 7] = 0.056
    x[..., 3:6] *= 2
    x[:5, 0, 3:6] = 0
    return x


@pytest.mark.parametrize("mode", ["zero", "unit", "fixed", "learned"])
def test_derivative_and_rotations(mode):
    x = synthetic()[:5]
    p = br.BASE.copy()
    if mode == "zero":
        p[:] = 0.0
    if mode == "learned":
        p = np.r_[p, 0.7]
    gamma = 1 / 12 if mode == "fixed" else 0
    y, j = br.derivative(x, p, gamma)
    dx = 1e-5
    for i in range(len(p)):
        d = np.eye(len(p))[i] * dx
        lo, hi = (br.derivative(x, p + u, gamma)[0] for u in (-d, d))
        np.testing.assert_allclose(j[:, i], (hi - lo) / (2 * dx), atol=2e-9, rtol=1e-8)
    with attitude.installed():
        m = Motion(
            TASKS["attitude_dev"], 36, dict(zero="blind", unit="rigid").get(mode, mode)
        ).double()
        if mode == "learned":
            m.extra["bracket"].data.fill_(p[12])
        np.testing.assert_allclose(m(torch.tensor(x)).detach().numpy()[:, -1, 0], y, atol=2e-15)


def test_training_only_recovery():
    x = synthetic()
    p = br.BASE.copy()
    p[[0, 1, 4, 8, 11]] += [0.025, 0.1, 0.013, 0.03, -0.03]
    fitted = {}
    for k in br.METHODS:
        q = np.r_[p, 0.19] if k == "ls_learned" else p
        y = br.derivative(x, q, 1 / 12 if k == "ls_fixed" else 0)[0]
        answer = br.fit(x, y, k)
        assert answer["status"] > 0 and answer["singular"][-1] > 0
        np.testing.assert_allclose(answer["par"], q, atol=1e-9)
        fitted[k] = answer
    raw = np.repeat(x[..., 3:6], 16, 1)
    forecasts = br.orientations(x, raw, 0.056 / 16, fitted)
    for k in ("unit", "ls"):
        np.testing.assert_allclose(forecasts[k], forecasts[k + "_full"], atol=1e-13)
        assert np.linalg.norm(forecasts[k] - forecasts[k + "_reverse"]) > 0.01
        assert np.linalg.norm(forecasts[k] - forecasts[k + "_mean"]) > 0.01
