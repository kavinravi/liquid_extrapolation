"""Check period indexing, withheld loops, geometry and model interventions without ring labels."""

from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from harness import TASKS, build_model
from harness.evaluation import check_model, check_training, evaluate
from harness.plan import assignment
from harness.tasks import validate_bank
from rings import installed
from rings.data import (
    N,
    OFFSETS,
    SCALE,
    TASK_NAMES,
    encoding,
    metrics,
    sequence,
    split,
    testing as select,
    traces,
    training,
)
from scripts.ring_extract import SAMPLES

CFG = json.loads(Path("configs/ring_pilot.json").read_text())


def simulated():
    phase = np.arange(SAMPLES) / SAMPLES
    f = 2 * np.pi * phase
    b = np.sin(f)
    h = 30 * np.sin(f) + 15 * np.cos(f)
    periods = 1 / np.array([10, 20, 150, 400, 1000, 2000])
    loops = np.array([np.stack((phase * t, b, h), axis=1) for t in periods]).astype("f")
    return dict(loops=loops, seconds=periods, area=np.full(6, 15 * np.pi))


def test_split():
    assert list(TASK_NAMES) == CFG["tasks"] and len(CFG["models"]) == 26
    assert Counter(assignment(t, v, 4) for t in TASK_NAMES for v in CFG["seeds"]) == {
        i: 4 for i in range(4)
    }
    for f, k in [
        (10, "slow"),
        (20, "slow"),
        (400, "train"),
        (150, "id"),
        (1000, "fast"),
        (2000, None),
    ]:
        assert split(f"35/SIN_Bp_1p00T_f_{f}Hz") == k
        assert split(f"20/SIN_Bp_1p00T_f_{f}Hz") is None
    assert split("35/QDC_Bp_1p00T") is None
    assert split("35/PWM_B1_1p00T_f_200Hz_mf_21_ma_0p95") is None
    assert split("35/PWM_B1_0p75T_f_200Hz_mf_21_ma_0p95") == "pwm"


def test_clocks_and_periods():
    data = simulated()
    ids, starts = training(np.arange(6), 51, 8)
    b, h, dt = traces(data, ids, starts)
    assert np.all(dt > 0)
    np.testing.assert_allclose(dt.sum(1), data["seconds"][ids], rtol=1e-10)
    x, y = sequence(data, ids, starts, "ring_speed")
    for v in (x, y):
        np.testing.assert_array_equal(v[:, :N], v[:, N:])
    np.testing.assert_allclose(y[:, :N, 0] * SCALE, h, atol=5e-6)
    np.testing.assert_array_equal(x[:, :N, 0], b)
    alt = encoding(b, dt, "ring_time")
    assert not alt[:, :, 1].any()
    np.testing.assert_array_equal(alt[..., 2], x[:, :N, 2])
    np.testing.assert_allclose(alt[..., 2] / 0.25 / (N * 200), dt, rtol=1e-7)
    travel = encoding(b, dt, "ring_travel")
    np.testing.assert_array_equal(travel[..., :2], x[:, :N, :2])
    assert (encoding(b, dt, "ring_step")[..., 2] == 0.25).all()
    perturbed = b.copy()
    perturbed[:, 16:20] -= 0.1
    for task in TASK_NAMES:
        np.testing.assert_array_equal(
            encoding(b, dt, task)[:, :16], encoding(perturbed, dt, task)[:, :16]
        )
    data["loops"][:, :, 2] *= -2
    shifted, _ = sequence(data, ids, starts, "ring_speed")
    np.testing.assert_array_equal(x, shifted)


def test_work_and_projection():
    data = simulated()
    ids, starts = select(np.arange(6), 4)
    assert len(ids) == 4 * len(OFFSETS)
    b, h, _ = traces(data, ids, starts)
    actual = metrics(b, h, h, data["area"][ids])
    assert actual["rmse"] == actual["work"] == 0
    assert actual["dense"] == pytest.approx(1 - np.sinc(2 / N), rel=1e-5)
    assert actual["floor"] == pytest.approx(15 / np.sqrt(2), rel=1e-6)
    stat = metrics(b, h, 30 * b, data["area"][ids])
    assert stat["work"] == pytest.approx(1)
    assert stat["rmse"] == pytest.approx(stat["floor"], rel=1e-6)
    assert metrics(b, h, -h, data["area"][ids])["negative"] == 1
    with pytest.raises(ValueError, match="Degenerate"):
        metrics(b * 0, h, h, data["area"][ids])
    with pytest.raises(ValueError, match="Undefined"):
        metrics(b, h, h, data["area"][ids] * 0)


@pytest.mark.parametrize("name", CFG["models"])
def test_models(name):
    data = simulated()
    groups = {
        "train": np.array([3]),
        "id": np.array([2]),
        "slow": np.array([0, 1]),
        "fast": np.array([4]),
    }
    with (
        patch("rings.records", return_value=data),
        patch("rings.groups", return_value=groups),
        patch("rings.data.records", return_value=data),
        patch("rings.data.groups", return_value=groups),
        installed(),
    ):
        task = TASKS["ring_speed"]
        model = build_model(task, CFG["models"][name], 16)
        bank = task.batches(73, 4, 5)
        validate_bank(task, bank)
        x, y = bank.pop("train")
        check_training(model, task, x)
        check_model(model, task, x)
        (model(x) - y).square().mean().backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all()
            for p in model.parameters()
            if p.requires_grad
        )
        result = evaluate(model, task, bank=bank, batch_size=4)
        assert (
            np.isfinite(result.primary)
            and result.primary == result.metrics["slow"]["rmse"]
        )
        assert "work_1" in result.metrics["slow"]
