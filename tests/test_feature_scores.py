"""Check feature alignment, intervention arithmetic and independent regeneration."""

import numpy as np
import pytest
import torch

import feature
from harness import TASKS
from scripts.feature_scores import grid, measure, moments, verify


@pytest.mark.parametrize("law", feature.LAWS)
def test_measure(law):
    torch.manual_seed(91)
    with feature.installed():
        task = TASKS["feature_" + law]
        bank = task.batches(19, 4, 8)
        net = feature.model(task, 8, rule="feedback", kind="raw", table=True)
        with torch.no_grad():
            net.base.table[:, 0] = torch.tensor(feature.GAINS) / 16
            net.score.out.bias.add_(1.0)
            pred = {k: net(x).numpy() for k, (x, _) in bank.items() if k != "train"}
        truth = verify(law, 19, bank)
        row, arr = measure(net, law, bank, truth, pred, 4)
        assert row["weak_cpu_gap"] == 0
        assert abs(row["mean"]) > 0.4
        assert row["score_error"] > row["centered_error"]
        # A constant intercept becomes another source of variance when multiplied by random gains.
        rms = np.sqrt(np.mean(np.square(feature.GAINS))) * row["sd"]
        residual = np.std(feature.GAINS) * row["mean"]
        np.testing.assert_allclose(
            row["alignment"], row["correlation"] * rms / np.hypot(rms, residual), atol=1e-12
        )
        with torch.no_grad():
            net.score.out.bias.sub_(float(row["mean"]))
            np.testing.assert_allclose(
                net(bank["weak"][0]).numpy(), arr["weak_centered"], atol=5e-6
            )
        bank["weak"][1][1, 0] += 1.0
        with pytest.raises(AssertionError):
            verify(law, 19, bank)


@pytest.mark.parametrize("kind", ("rotated", "stein"))
def test_moments(kind):
    torch.manual_seed(25)
    net = feature.Learned(12, "linear", kind, False, False).double()
    row = moments("radial", net, 64)
    assert abs(row["mean"]) < 1e-12
    assert row["sd"] > 0
    if kind == "rotated":
        assert abs(row["correlation"]) < 1e-12
    x, w, t = grid("radial", 64)
    y = net.score(x).detach().numpy().reshape(-1)
    np.testing.assert_allclose(
        row["correlation"], (w * y * t).sum() / np.sqrt((w * y * y).sum()), atol=1e-14
    )
