import io

import numpy as np
import pytest
import torch

import transients as tr
from harness import TASKS
from harness.tasks import validate_bank
from transients.record import readings, windows


def fake():
    g = np.random.default_rng(840)
    a = g.normal(size=(55, 97, 16)).astype("f")
    u = g.uniform(size=(55, 2, 2))
    t = np.broadcast_to(np.arange(97, dtype=float) * 0.5, (55, 97))
    return (15, 20, 20), (a, u, t)


def test_split_boundaries_and_alignment():
    u = np.zeros((100000, 2))
    for i in (10, 1210, 56399, 60000, 65200, 76400, 81200, 96399):
        u[i:, 0] += 1
    a, b, c = windows(u)
    assert a.tolist() == [1210, 56399]
    assert b.tolist() == [65200]
    assert c.tolist() == [81200, 96399]
    stream = io.BytesIO(
        ("\n".join(" ".join([str(i)] * 19) for i in range(22))).encode()
    )
    idx = np.array([[5, 6, 10], [6, 8, 9], [0, 7, 21]])
    np.testing.assert_array_equal(readings(stream, idx)[..., 2], idx)


def test_training_only_standardization_and_identity(tmp_path):
    (n, _, _), (y, u, t) = fake()
    data = {"co_y": y, "co_u": u, "co_time": t}
    a = tr.normalized(data, "co", n)
    y[n:] += 100
    b = tr.normalized(data, "co", n)
    assert np.array_equal(a[0][:n], b[0][:n])
    np.testing.assert_allclose(a[0][:n, ::2].std(axis=(0, 1)), 1, atol=1e-6)
    p = tmp_path / "bad.npz"
    np.savez(p, **data)
    with pytest.raises(ValueError, match="Wrong event file"):
        tr.load(p)


def test_endpoint_metrics_and_controls(monkeypatch):
    counts, data = fake()
    monkeypatch.setattr(tr, "records", lambda mix: (counts, data))
    with tr.installed():
        task = TASKS["array_co"]
        bank = task.batches(51, 128, 200)
        validate_bank(task, bank)
        cal = TASKS["array_co_cal"].batches(51, 128, 200)
        assert set(cal) == {"train", "id"}
        for k in cal:
            torch.testing.assert_close(cal[k], bank[k])
        x, y = bank["longer"]
        torch.testing.assert_close(bank["logged"], bank["longer"])
        np.testing.assert_allclose(
            x[:, :2, 16:18].numpy(), np.repeat(data[1][35:, :1], 2, axis=1)
        )
        np.testing.assert_allclose(
            x[:, 2:, 16:18].numpy(), np.repeat(data[1][35:, 1:], 6, axis=1)
        )
        for k in ("regular", "equal", "uneven"):
            xx, yy = bank[k]
            torch.testing.assert_close(xx[:, ::3, :18], x[..., :18])
            torch.testing.assert_close(yy[:, 2::3], y)
            assert torch.all(xx[..., 18].reshape(20, 8, 3).sum(2) == 0.75)
            pred = yy.clone()
            pred[:, :8] += 7
            pred[:, 8::3] += 1
            r = tr.scores(pred, yy, pred)
            assert r["event"] == pytest.approx(1)
            assert all(r["group" + str(i)] == pytest.approx(1) for i in range(8))
        with pytest.raises(ValueError, match="Invalid hold"):
            tr.encode(data, np.array([1]), np.array([[13, 12, 71]]))
