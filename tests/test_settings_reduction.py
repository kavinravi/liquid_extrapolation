import torch

from harness import TASKS
from scripts.settings_reduction import recognized, repeat
from settings import installed
from settings.models import model


def test_pilot_failure_scope():
    error = "ValueError: Model failed row_order probe, max error 2.867e-05"
    assert recognized("soft_basis", error)
    assert not recognized("mlp", error)
    assert not recognized("basis", error + " extra")
    assert not recognized("basis", error.replace("row_order", "prefix"))


def test_repeat_keeps_model_and_weights():
    with installed(), torch.random.fork_rng():
        torch.manual_seed(58)
        task = TASKS["settings_open"]
        net = model(task, 32, kind="basis", rule="four").eval()
        original = net.attention.net
        with torch.no_grad():
            original.extra.normal_(std=0.01)
        bank = task.batches(202, 8)
        saved = {k: net(x[:4]) for k, (x, _) in bank.items()}
        for split, y, flip in repeat(net, bank):
            torch.testing.assert_close(torch.from_numpy(y), saved[split], atol=1e-4, rtol=0)
            assert (y == flip).all()
        assert original is net.attention.net
