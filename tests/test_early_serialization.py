import pytest

from early import installed, summary
from harness import TASKS
from harness.plan import digest


@pytest.mark.parametrize("name", ["early_dev", "early_test"])
def test_saved_float32_predictions_produce_serializable_scores(name):
    with installed():
        bank = TASKS[name].batches(1337, 64)
    truth = {k: y.numpy() for k, (_, y) in bank.items()}
    predictions = {k: -y for k, y in truth.items()}
    scores = summary(predictions, truth)
    assert scores["id"]["error"] == 1
    assert len(digest({"metrics": scores})) == 64


def test_unsuccessful_validation_counts_as_compute_only():
    from scripts import gpu_usage, sweep_audit

    path = sweep_audit.OUT / "early_serialization"
    row = sweep_audit.study(path)
    timer = gpu_usage.harness_times(path / "report")
    assert row["failed"] == timer["failed"] == timer["attempts"] == 64
    assert row["complete"] == timer["replayed"] == timer["replay_s"] == 0
    assert timer["trial_s"] > timer["train_s"] > 0
