"""Short-only training, independent extrapolation checks and model compatibility."""

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from harness import TASKS, build_model
from harness.evaluation import check_model, check_training, evaluate
from harness.tasks import validate_bank
from probes import (
    CHANNELS,
    TASK_NAMES,
    TICKS,
    bank,
    installed,
    observations,
    simulate,
    summarize,
)
from scripts.probe_curve import TIMES, traces

CFG = json.loads(Path("configs/probe_pilot.json").read_text())


def test_references():
    assert CFG["tasks"] == list(TASK_NAMES)
    assert len(TICKS) == len(set(TICKS)) and set(TIMES[1:]) <= set(TICKS)
    step = traces(np.linspace(0.4, 6, 15), np.r_[0, np.linspace(1, 3.6, 9)])
    sizes = [1, 3, 3]
    for name, n in zip(TASK_NAMES, sizes, strict=True):
        t, z = observations(name, 133)
        assert z.shape == (n, 3, 150) and t[-1] == 0.325
        if name != "probe_noisy":
            np.testing.assert_allclose(z[-1].T, step, atol=1e-14, rtol=0)
        else:
            clean = observations("probe_nine", 133)[1]
            assert 0 < abs(z - clean).max() <= 0.005


@pytest.mark.parametrize("name", TASK_NAMES)
def test_no_long_steps_or_new_labels(name):
    x, y = [a.numpy() for a in bank(name, 417, 83)]
    assert (x[..., 1] == 0).all() and x[..., 2].max() <= 0.325
    assert x.shape == (83, 3, 3) and y.shape == (83, 3, CHANNELS)
    t, z = observations(name, 417)
    for row, target in zip(x, y, strict=True):
        assert (row[:, 2] == row[0, 2]).all()
        idx = abs(t - row[0, 2]).argmin()
        assert np.isclose(t[idx], row[0, 2])
        impulse = np.diff(z[idx], axis=0, prepend=0)
        manual = np.array([np.convolve(row[:, 0], h)[:3] for h in impulse.T])
        np.testing.assert_allclose(manual.T, target, atol=2e-7, rtol=0)
    if name != "probe_noisy":
        np.testing.assert_allclose(simulate(x[..., 0], x[..., 2]), y, atol=2e-7, rtol=0)


def test_query_batches():
    with installed():
        other = None
        for name in TASK_NAMES:
            task = TASKS[name]
            data = task.batches(635, 37, 5, case_seed=725)
            validate_bank(task, data)
            data.pop("train")
            assert data["one"][0].shape == (len(TICKS), 2, 3)
            torch.testing.assert_close(data["one"][1][:, 0], data["eight"][1][:, -1])
            if other is not None:
                for k in data:
                    torch.testing.assert_close(other[k], data[k], rtol=0, atol=0)
            other = data
            truth = {k: y.numpy() for k, (_, y) in data.items()}
            perturbed = {k: x.copy() for k, x in truth.items()}
            perturbed["one"][:, 1] += 1
            perturbed["eight"][:, :7] -= 1
            assert all(x["rmse"] == 0 for x in summarize(perturbed, truth).values())
    assert all(k not in TASKS for k in TASK_NAMES)


@pytest.mark.parametrize("key", list(CFG["models"]))
def test_models(key):
    torch.manual_seed(703)
    with installed():
        task = TASKS["probe_nine"]
        data = task.batches(21, 18, 8)
        model = build_model(task, CFG["models"][key], 16)
        x, y = data.pop("train")
        check_training(model, task, x)
        loss = (model(x) - y).square().mean()
        loss.backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
        )
        check_model(model, task, data["one"][0])
        result = evaluate(model, task, bank=data)
        assert np.isfinite(result.primary)
        if key.startswith("anchor_"):
            x = x.clone()
            x[..., 2] = 1e6
            torch.testing.assert_close(
                model(x), x[..., :1].expand(-1, -1, CHANNELS), atol=2e-6, rtol=0
            )
        if key.startswith("filters_") and key != "filters_end":
            split = data["eight"][0]
            coarse = data["one"][0]
            torch.testing.assert_close(
                model(split)[:, -1], model(coarse)[:, 0], atol=1e-6, rtol=0
            )
