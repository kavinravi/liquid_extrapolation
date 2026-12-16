"""Complementary calibration, physical matching, odd symmetry and exact bounds."""

from itertools import product

import numpy as np
import pytest
import torch

from harness import TASKS
from harness.evaluation import evaluate
import joint as j
from scripts import joint_contrasts as tests
from scripts import joint_controls as controls


def additive_errors(x, y):
    return 0.5 * (1 - np.sign(x) * np.sign(y))


def test_tied_and_strict_limits():
    truth = np.array([[1, -1], [-1, 1]])
    losses = []
    for a, b, c, d in product(range(-2, 3), repeat=4):
        scores = np.array([[a], [b]]) + np.array([[c, d]])
        losses.append(additive_errors(scores, truth).mean())
    assert min(losses) == 0.25
    assert np.array_equal(
        additive_errors(np.ones_like(truth), truth).mean(0), [0.5, 0.5]
    )


@pytest.mark.parametrize("kind", ["usual", "shift", "novel"])
def test_identity_and_deadlines(kind):
    x, y = j.population(7901, 48, kind)
    c, d = x.T.reshape(2, 4, 2, 2, -1)
    np.testing.assert_array_equal(c[:, :, 0], c[:, :, 1])
    np.testing.assert_array_equal(d[:, 0], d[:, 1])
    z = y.reshape(4, 2, 2, -1, 4)
    np.testing.assert_array_equal(z[:, 0, :, :, 1], z[:, 1, :, :, 1])
    assert np.all(z[:, :, 0, :, :3] > 0) and np.all(z[:, :, 1, :, :3] < 0)
    np.testing.assert_array_equal(z[:, :, 0], -z[:, :, 1])
    assert np.all(z[:, 0, 0, :, -1] < 0) and np.all(z[:, 1, 0, :, -1] > 0)
    assert additive_errors(np.sin(c), z[..., 3]).mean() == 0.5
    assert additive_errors(np.sin(d), z[..., 3]).mean() == 0.5


def test_training_input_and_scales():
    with j.installed():
        a, b = [TASKS[n].batches(7902, 256, 10000) for n in j.TASK_NAMES]
    for k in a:
        assert torch.equal(a[k][0], b[k][0])
    x, y = a["train"]
    assert x.shape == (10000, 2, 3) and (x[:, :, 2] == 0.4).all()
    assert (y[:, 0] == 0).all() and (y[:, 1].sign() == y[:, 1, :1].sign()).all()
    torch.testing.assert_close(b["train"][1][:, 1, 2], 4 * (y[:, 1, 1] - y[:, 1, 2]))
    assert torch.equal(a["half"][0][:, :, 0] * 4, a["double"][0][:, :, 0])
    assert torch.equal(a["half"][1] * 4, a["double"][1])
    assert torch.equal(a["id"][0][:, :, :2], a["usual"][0][:, :, :2])


@pytest.mark.parametrize("name", j.TASK_NAMES)
def test_no_interaction_and_correct_projection(name):
    with j.installed():
        task = TASKS[name]
        data = task.batches(7903, 256)
        for arm in ("swiglu", "liquid"):
            torch.manual_seed(97)
            model = j.Predictor(task, 32, arm=arm, mode="local")
            out = evaluate(model, task, bank=data)
            p = out.predictions
            level = p["id"][:, 1, 1]
            aux = p["id"][:, 1, 2]
            expected = level + (
                4 * aux if name == "joint_slope" else 16 * (level - aux)
            )
            np.testing.assert_allclose(p["usual"][:, 1, 2], expected, atol=1e-6)
            if arm == "swiglu":
                assert all(out.metrics[k]["error"] == 0.5 for k in j.GROUPS)
            x = data["usual"][0]
            flipped = x.clone()
            flipped[:, 1, 0] *= -1
            torch.testing.assert_close(model(x), -model(flipped), atol=1e-6, rtol=1e-6)


def test_summaries():
    with j.installed():
        bank = TASKS["joint_levels"].batches(7905, 128, 256)
    truth = {k: y.numpy() for k, (_, y) in bank.items() if k != "train"}
    for g, d in j.summarize(truth, truth).items():
        assert d["error"] == d["rmse"] == 0
    tied = j.summarize({k: np.zeros_like(a) for k, a in truth.items()}, truth)
    assert all(
        tied[g]["either_flip"] == tied[g]["either_stable"] == 0.75 for g in j.GROUPS
    )
    pred = controls.predict(bank)
    assert set(pred) == set(controls.CONTROLS)
    assert all(set(j.summarize(q, truth)) == set(truth) for q in pred.values())


def test_grid():
    assert len(set(tests.hypotheses())) == 17510
    assert len(tests.MODELS) == 34
    assert len(controls.SEEDS) == len(set(controls.SEEDS)) == 32
