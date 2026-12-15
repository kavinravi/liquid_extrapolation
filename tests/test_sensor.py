import torch
import pytest

from evidence import SYSTEMS
from harness import TASKS
from sensor import installed, table


@pytest.mark.parametrize("rule", ["feedback", "linear", "bounded", "sum"])
def test_scaled_table(rule):
    from evidence.models import Controller

    assert "turn" not in SYSTEMS
    with installed(), torch.random.fork_rng():
        torch.manual_seed(2)
        task = TASKS["evidence_turn"]
        x, y = task.batches(984, 8)["mild"]
        assert x.shape == (8, 64, 7) and y.abs().max() <= 1
        slow = Controller(32, "table", rule)
        fast = table(task, 32, rule=rule)
        with torch.no_grad():
            fast.table.normal_(std=0.1)
            slow.table.copy_(4 * fast.table)
        torch.testing.assert_close(slow(x), fast(x), rtol=0, atol=0)
        torch.testing.assert_close(
            4 * torch.autograd.grad(slow(x).sum(), slow.table)[0],
            torch.autograd.grad(fast(x).sum(), fast.table)[0],
        )
    assert "turn" not in SYSTEMS
