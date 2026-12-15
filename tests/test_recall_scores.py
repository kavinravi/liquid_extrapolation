import numpy as np
import pytest
import torch

from harness import TASKS
from harness.evaluation import predict
from keyed import LOOKUP
from recall import installed, model
from scripts.recall_scores import measure, metrics, weights


def test_loss_of_information_from_one_head():
    perfect = np.eye(4)[LOOKUP]
    r = metrics(perfect, perfect)
    assert r["exact"] == r["correct"] == 4 and r["delta_rms"] == 0
    p = np.ones_like(perfect) / 4
    r = metrics(p, p)
    assert r["correct"] == 0 and r["exact"] == 0
    assert np.isclose(r["delta_rms"], np.sqrt(0.75))


@pytest.mark.parametrize("mode", ["soft", "sharp", "projected"])
def test_compare_hard_prediction(tmp_path, mode):
    with installed(), torch.no_grad():
        net = model(TASKS["recall_spin"], 32, kind="basis", read=mode).eval()
        net.score.copy_(0.025 * torch.eye(4)[LOOKUP])
        data = TASKS["recall_spin"].batches(99, 9, 10)
        data = {k: data[k] for k in ("train", "id", "change")}
        p = predict(net, TASKS["recall_spin"], data, "cpu", 6)
        np.savez(tmp_path / "predictions.npz", **p)
        row, arr = measure(net, TASKS["recall_spin"], data, 6, tmp_path, mode != "projected")
        assert row["correct"] == 4 and row["exact"] == 0 and row["pulses"] == 15
        assert row["train_rmse"] > 0
        np.testing.assert_array_equal(arr["probability"], weights(net)[0].numpy())
        if mode != "projected":
            assert row["hard_change"] == row["oracle_change"]
            np.testing.assert_array_equal(p["id"], arr["soft_id"])
