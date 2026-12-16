import numpy as np
import pytest
import torch
from harness import TASKS, evaluation
from harness.tasks import validate_bank
from contexts import COUNT, META, KINDS, Prompt, episodes, installed, score


@pytest.mark.parametrize("kind", KINDS)
def test_twins_change_only_reading_and_swap_truth(kind):
    data = episodes(kind, 101, 22)
    x, y = data["longer"]
    first = x[:, 0, :META].reshape(len(x), COUNT, 4)
    assert (first[::2, :, 2] != first[1::2, :, 2]).any()
    assert torch.equal(first[::2, :, [0, 1, 3]], first[1::2, :, [0, 1, 3]])
    assert torch.equal(x[::2, :, META:], x[1::2, :, META:])
    assert not x[:, 1:, :META].any()
    assert not torch.equal(y[::2], y[1::2])
    for k in ("equal", "uneven"):
        q, z = data[k]
        assert torch.equal(q[::2, :, META:], q[1::2, :, META:])
        torch.testing.assert_close(y, z[:, 1::2])
        torch.testing.assert_close(x[:, 0, :META], q[:, 0, :META])
        torch.testing.assert_close(q[:, :, -1].view(22, COUNT, 2).sum(2), x[:, :, -1])
    y = y.numpy()
    oracle = score(y, y)
    center = y.astype(float).reshape(-1, 2, *y.shape[1:]).mean(1).repeat(2, 0)
    assert score(center, y)["rmse"] == pytest.approx(oracle["floor"])
    assert oracle["swapped"] == pytest.approx(2 * oracle["floor"])
    assert oracle["difference"] == pytest.approx(0)
    for v in (0.0, 1.0, 2.0):
        assert score(center + v, y)["rmse"] >= oracle["floor"] - 1e-12


def test_online_prediction_and_blind_control():
    with installed():
        task = TASKS["context_exchange"]
        data = task.batches(143, 16, 32)
        validate_bank(task, data)
        torch.testing.assert_close(
            data["train"], task.batches(143, 16, 32, case_seed=9)["train"]
        )
        for blind in (False, True):
            net = Prompt(task, 8, spec="liquid", blind=blind)
            evaluation.check_training(net, task, data["train"][0])
            out = evaluation.evaluate(net, task, bank=data)
            for k, p in out.predictions.items():
                if blind:
                    np.testing.assert_allclose(p[::2], p[1::2], atol=1e-7)
                    r = out.metrics[k]
                    assert r["rmse"] >= r["floor"] - 1e-8
                    assert r["difference"] == pytest.approx(r["floor"])
                else:
                    assert not np.array_equal(p[::2], p[1::2])
        with pytest.raises(ValueError):
            task.batches(3, 5, 64)
