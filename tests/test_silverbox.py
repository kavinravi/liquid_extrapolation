import numpy as np
import pytest
import torch

from harness import TASKS, build_model, evaluate
from silverbox.evaluate import (
    HOLDOUT,
    STARTS,
    TASK,
    TRAIN,
    WINDOW,
    Y_SCALE,
    archive,
    installed,
    windows,
)


def test_silverbox_boundaries(tmp_path):
    fake = tmp_path / "wrong.zip"
    fake.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Unexpected"):
        archive(fake)
    i = torch.arange(TRAIN.start, TRAIN.stop, dtype=torch.float64)
    train = torch.stack((i, i), -1)
    out = windows(train, 19, 6 * (8192 - 63), 60)
    starts = out["train"][1][:, 0, 0].double().mul(Y_SCALE).round().long()
    assert torch.equal(
        starts.sort().values, torch.cat([torch.arange(i, i + 8192 - 63) for i in STARTS])
    )
    assert starts.max() + WINDOW <= HOLDOUT["id"]
    assert HOLDOUT["id"] + 60 * WINDOW <= HOLDOUT["next"]
    assert HOLDOUT["next"] + 60 * WINDOW <= TRAIN.stop
    for k, idx in HOLDOUT.items():
        label = out[k][1].flatten().double().mul(Y_SCALE).round()
        np.testing.assert_array_equal(label.numpy(), np.arange(idx, idx + 60 * WINDOW))
    with pytest.raises(ValueError, match="Outside"):
        windows(train, 19, 0, 64)


def test_measurement_scope():
    names = set(TASKS)
    with installed():
        assert list(TASKS) == ["silverbox_dev"]
        net = build_model(
            TASK, {"factory": "silverbox.models:local", "kwargs": {"kind": "paired"}}, 16
        )
        train = torch.randn(TRAIN.stop - TRAIN.start, 2, dtype=torch.float64) * 0.01
        bank = windows(train, 1, 0, 4)
        result = evaluate(net, TASK, bank=bank)
        scores = result.metrics["next"]
        assert abs(scores["volts"] - result.primary * Y_SCALE) < 1e-12
        assert "quarter_4" in scores and "phase_16" not in scores
    assert set(TASKS) == names


def test_reference_has_no_teacher_inputs():
    from scripts.circuit_reference import METHODS, fit, simulate

    u = np.random.default_rng(382).normal(size=(3, 160))
    known = np.zeros((3, 160))
    for i in range(160):
        known[:, i] = 0.7 * known[:, i - 1] + 0.5 * u[:, i]
    for name in METHODS:
        coef, _ = fit(u, known, name)
        y = simulate(u, coef, name)
        np.testing.assert_allclose(y[:, :70], simulate(u[:, :70], coef, name), atol=1e-12)
        np.testing.assert_allclose(y, known, atol=1e-4)


def test_reference_training_subset():
    from scripts.circuit_reference import train_data

    i = torch.arange(TRAIN.start, TRAIN.stop, dtype=torch.double)
    _, y = train_data(torch.stack((i, i), -1))
    assert y.shape == (6, 8192)
    np.testing.assert_array_equal(np.round(y[:, 0] * Y_SCALE), STARTS)
    np.testing.assert_array_equal(np.round(y[:, -1] * Y_SCALE), np.array(STARTS) + 8191)
