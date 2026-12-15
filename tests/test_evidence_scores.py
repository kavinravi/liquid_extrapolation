import numpy as np
import pytest

from evidence import installed
from harness import TASKS
from scripts.evidence_scores import rebuild, score


def test_noise_removal_and_signal_loss():
    with installed():
        task = TASKS["evidence_array"]
        bank = task.batches(429, 8, 2, case_seed=98)
        truth, paired = rebuild(task.name, 429, {"case_seed": 98}, bank)
        pred = {k: y.numpy() for k, (_, y) in bank.items() if k != "train"}
        pure = {k: np.zeros_like(pred[k]) for k in paired}
        r = score(pred, bank, truth, pure)
        assert r["weak"] == r["reversal"] == 0
        assert r["weak_signal"] == r["weak_correlation"]
        assert r["weak_zero"] == r["weak_delta"]
        np.testing.assert_array_equal(
            paired["weak"][0][..., 4].numpy(), truth["weak_noise"].astype(np.float32)
        )
        assert r["weak_sign_mse"] == pytest.approx(r["weak_power"] - 2 * r["weak_correlation"] + 1)
        assert r["weak_sign_mse"] == r["weak_bayes_mse"]
        bank["train"][0][0, 0, 0] = 100
        with pytest.raises(AssertionError):
            rebuild(task.name, 429, {"case_seed": 98}, bank)
