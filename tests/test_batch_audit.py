import numpy as np
import pytest
import torch
from torch import nn

from harness import get_task
from harness.evaluation import predict
from scripts.batch_audit import audit


class RareFlip(nn.Module):
    def __init__(self, single_only):
        super().__init__()
        self.single_only = single_only

    def forward(self, x):
        change = len(x) > 1 and (x.dtype == torch.float32 or not self.single_only)
        bit = x[..., 0] * (2 * int(change) - 1)
        return 1e-11 * torch.stack((bit, -bit), -1)


@pytest.mark.parametrize("fallback_ok", [False, True])
def test_discrete_flip_in_last_row(fallback_ok):
    task = get_task("register")
    x = torch.zeros(5, 4, task.input_dim)
    x[-1, -1, 0] = 1
    bank = task.batches(45, 5)
    bank["id"] = (x, torch.zeros(5, 4, dtype=torch.long))
    model = RareFlip(fallback_ok)
    info, raw = audit(model, task, bank, batch_size=2)
    assert model.training
    assert info["id"]["32"]["flips"] == 1
    assert info["id"]["failed_rows"] == int(not fallback_ok)
    np.testing.assert_array_equal(raw["id_32_changed"].any(1), [False] * 4 + [True])
    assert raw["id_64_changed"].shape == (5, 4)
    with pytest.raises(ValueError, match="partner"):
        audit(model, task, bank, batch_size=1)


def test_matches_native_rollouts_and_preserves_original_bank():
    task = get_task("switching")
    bank = task.batches(12, 3)
    x = bank["dt1"][0].clone()
    model = nn.Linear(task.input_dim, task.output_dim)
    model.eval()
    info, raw = audit(model, task, bank, batch_size=3)
    native = predict(model, task, bank, "cpu", 3)
    assert info.keys() == native.keys()
    assert not model.training and torch.equal(x, bank["dt1"][0])
    for key, original in native.items():
        np.testing.assert_array_equal(raw[key + "_32_batch"], original)
        assert info[key]["failed_rows"] == 0
    assert info["dt1_fine"]["length"] == 2 * info["dt1"]["length"]


def test_detects_rare_nonfinite_evaluation():
    task = get_task("register")
    bank = task.batches(17, 4)
    net = nn.Linear(task.input_dim, task.output_dim)
    with torch.no_grad():
        net.weight[0, 1] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        audit(net, task, bank)
