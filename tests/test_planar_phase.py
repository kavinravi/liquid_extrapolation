import numpy as np
import pytest
import torch

import readouts
from planar.models import Field
from scripts.planar_phase import deploy, design, fit, integrated, translate


def test_joint_regression_and_recovered_constant_model():
    torch.manual_seed(283)
    params = np.array([[0.03, -0.02], [-0.01, 0.03], [0.025, -0.01]])

    def corrections(x):
        return params[0] / (4 * x[..., 4:].astype(float)) + params[1:][x[..., 2].astype(int)]

    x = readouts.generate(283, "train", 512)
    trace = fit(x, corrections(x))
    np.testing.assert_allclose(trace["joint"], params, rtol=0, atol=2e-15)
    assert np.linalg.norm(trace["through_residual"]) > 0.1
    assert np.linalg.norm(trace["shared_residual"]) > 0.1
    original = Field(None, 32, "field").eval()
    with torch.no_grad():
        original.sensor.normal_()
    state = original.state_dict()
    net = deploy(state, "joint", trace)
    for split in ("id", "switch", "mixed"):
        x = readouts.generate(972, split, 252)
        z = x[:, 0, :2] + design(x)[:, 1:] + integrated(x, corrections(x))
        sensor = 2 * state["sensor"].double().numpy()
        y = readouts.observe(z, sensor)
        with torch.no_grad():
            actual = net(torch.from_numpy(x))[:, -1, 0].numpy()
        np.testing.assert_allclose(actual, y, rtol=0, atol=5e-5)
        np.testing.assert_allclose(
            readouts.observe(z - params[0], translate(sensor, params[0])), y, rtol=0, atol=1e-13
        )
    x = readouts.generate(283, "train", 64)
    x[..., 2] = 1
    with pytest.raises(ValueError, match="Degenerate"):
        fit(x, corrections(x))


def test_parameter_recovery_and_prediction_are_separate():
    from itertools import product

    from scripts.planar_phase_summary import (
        CONTROLS,
        HYBRIDS,
        METRICS,
        PANELS,
        SEEDS,
        compute,
    )

    data = {}
    diag = {}
    for p, m, s in product(PANELS, HYBRIDS, SEEDS):
        for v in ("joint", *CONTROLS):
            values = dict.fromkeys(METRICS, 0.1 if v == "joint" else 0.7)
            data[p, m + "_" + v, s] = dict(first=True, id_ok=(v != "joint"), **values)
        diag[p, m, s, "rate"] = (0.05, 0.35, True)
        diag[p, m, s, "phase"] = (None, None, False) if s == SEEDS[0] else (0.35, 0.1, True)
    tests, draws = compute(data, diag)
    assert len(draws) == 59136
    for r in tests:
        assert r["direction"] == int(r["metric"] == "rate")
        assert r["p_holm"] == pytest.approx(1848 * 2**-31 if r["direction"] else 1)
