"""Check the switching pilot against exact identities and the standard plug-in API."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from harness import TASKS, build_model
from harness.evaluation import check_model, check_training, evaluate
from harness.plan import assignment
from harness.tasks import validate_bank
from switchpaths import (
    N,
    SCALE,
    TASK_NAMES,
    contrast,
    decode,
    installed,
    sample,
    tables,
)

CFG = json.loads(Path("configs/modes_pilot.json").read_text())


def test_pairing_and_calibration():
    assert CFG["tasks"] == list(TASK_NAMES)
    assert len(CFG["models"]) == 29
    assert Counter(assignment(t, s, 4) for t in TASK_NAMES for s in CFG["seeds"]) == {
        i: 6 for i in range(4)
    }
    clean, observed = [sample(name, 21, 9000, True) for name in TASK_NAMES[1:]]
    torch.testing.assert_close(clean[0], observed[0], rtol=0, atol=0)
    noise = decode(observed[1].numpy()) - decode(clean[1].numpy())
    assert 0.00499 < np.max(abs(noise)) < 0.0050001
    seen = {}
    for x, y in zip(*observed, strict=True):
        key = x.numpy().tobytes()
        np.testing.assert_array_equal(seen.setdefault(key, y), y)
    assert 2500 < len(seen) <= 8 * 7**3
    x, y = sample("modes_once", 21, 2000, True)
    assert (x[..., 0] == 1).all() and x[..., 2].max() <= 0.325
    assert (x[..., 1].diff().abs().sum(1) <= 1).all()
    assert not y[..., 1].any() and clean[1][..., 1].any()


def test_forecast_completion_and_factorization():
    rates = torch.tensor(
        [[[0.4], [3.6]], [[1.0], [6.0]], [[1.0], [3.6]]], dtype=torch.float64
    )
    with installed():
        data = TASKS["modes_return"].batches(0, 65, 200)
        validate_bank(TASKS["modes_return"], data)
    for x, y in data.values():
        gap = contrast(x.double(), rates).squeeze(-1) * (2 * 378 / 6451)
        torch.testing.assert_close(gap, y[..., 1].double() / SCALE, rtol=0, atol=3e-9)
    y = decode(data["probe"][1].numpy())
    np.testing.assert_allclose(y[0, -1], [0.557396592, 0.541484792], atol=3e-8, rtol=0)
    np.testing.assert_array_equal(y[0], y[1, :, ::-1])
    torch.testing.assert_close(
        data["fine"][1][:, -1], data["coarse"][1][:, -1], rtol=0, atol=0
    )
    table = decode(data["fine"][1][:, -1].numpy()).reshape(N + 1, N + 1, 2)
    for x, t in zip(*data["balanced"], strict=True):
        estimate = table[N, N].copy()
        i = j = 0
        for m in x[:, 1]:
            if m:
                j += 1
            else:
                estimate += table[i, j] - table[i + 1, j]
                i += 1
        assert i == j == N
        np.testing.assert_allclose(estimate, decode(t[-1].numpy()), atol=4e-7, rtol=0)


def test_contrast_with_unfamiliar_rates():
    rates = torch.rand(3, 2, 9, dtype=torch.float64) * 10 + 0.2
    x = tables()
    short = x["coarse"][0].double()
    fine = x["fine"][0].double()
    a = contrast(short, rates)
    torch.testing.assert_close(
        a[:, -1], contrast(fine, rates)[:, -1], rtol=1e-6, atol=2e-7
    )
    swapped = fine.clone()
    swapped[..., 1] = 1 - swapped[..., 1]
    torch.testing.assert_close(
        contrast(swapped, rates), -contrast(fine, rates), rtol=1e-10, atol=1e-13
    )
    torch.testing.assert_close(a[:, :2], torch.zeros_like(a[:, :2]), rtol=0, atol=1e-13)


@pytest.mark.parametrize("name", CFG["models"])
def test_models(name):
    with installed():
        task = TASKS["modes_return"]
        model = build_model(task, CFG["models"][name], 16)
        data = task.batches(31, 8, 8)
        train, y = data.pop("train")
        check_training(model, task, train)
        check_model(model, task, train)
        (model(train) - y).square().mean().backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all()
            for p in model.parameters()
            if p.requires_grad
        )
        result = evaluate(model, task, bank=data, batch_size=128)
        assert np.isfinite(result.primary)
        assert set(result.predictions) == set(data)
        if name.startswith("return_"):
            probe = result.predictions["probe"]
            np.testing.assert_allclose(probe[0], probe[1] * [1, -1], atol=1e-6)
            np.testing.assert_allclose(probe[:, :2, 1], 0, atol=1e-6)
        if name.startswith("bank_"):
            a, b = [result.predictions[k][:, -1] for k in ("coarse", "fine")]
            np.testing.assert_allclose(a, b, rtol=2e-4, atol=8e-6)
