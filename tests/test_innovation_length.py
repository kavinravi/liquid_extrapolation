import json

import numpy as np
import pytest
import torch

from harness import TASKS
from harness.runner import initialize
from scripts.innovation_length import MODELS, feedback, terminal, verify, effective
from sensor import installed
from src.pilot import ROOT


def panel():
    cfg = json.loads((ROOT / "configs/innovation_replication.json").read_text())
    with installed():
        nets = {
            a: initialize(TASKS["evidence_turn"], cfg["models"][a], 32, 24321, "cpu")
            .double()
            .eval()
            for a in MODELS
        }
    with torch.no_grad():
        nets["learn_0"].offset.fill_(0.04)
        nets["learn_1"].offset.fill_(-0.075)
    return nets


@pytest.mark.parametrize("n,k", [(16, 0), (32, 2), (61, 0.3), (128, 1.5)])
def test_full_equivalence(n, k):
    x = np.random.default_rng(1351).normal(size=(n, 5))
    nets = panel()
    answers, params = terminal(x, 2, -2.5, k, nets)
    assert len(answers) == 14
    assert max(verify(x, 2, nets, answers).values()) < 1e-12
    prior = 0
    for a in x:
        update = np.tanh(-2.5 * a / np.sqrt(n))
        current = np.exp(-k / n) * prior
        prior = (current + update) / (1 + current * update)
    np.testing.assert_allclose(answers["known_late_feedback"], prior, atol=1e-13)
    for label in ("learn_0", "learn_1"):
        np.testing.assert_allclose(params[label + "_half_effective"], params[label + "_gain"])
        if n != 16:
            assert not np.allclose(answers[label + "_half"], answers[label])


def test_rates_and_zero_rate_limit():
    x = np.array([[1.0], [2.0], [3.0]])
    f = feedback(x, np.array([1.0, -2.0]), np.array([0.0, 0.5]))
    np.testing.assert_allclose(f[0, 0], np.tanh(6 / np.sqrt(3)))
    assert effective(0.5, 65536) == 1
    assert effective(1, 65536) == 1 / 64
    with pytest.raises(ValueError):
        feedback(x, np.array([1.0]), np.array([-1.0]))
