import pytest
import torch

from conditional import installed, model
from harness import TASKS
from scripts.conditional_scores import project, propagation, retrieval
from settings import D


@pytest.mark.parametrize("soft", [False, True])
def test_key_intervention(soft):
    with installed(), torch.random.fork_rng():
        torch.manual_seed(50)
        task = TASKS["conditional_tilt"]
        x = task.batches(419, 13)
        net = model(task, 32, kind="basis", soft=soft).eval()
        with torch.no_grad():
            net.attention.net.extra.normal_(std=0.015)
        old = net(x["joint"][0])
        data, row = {}, {}
        retrieval(net, task, x, 8, data, row)
        assert row["argmax"] == 1 and row["exact_keys"] == 0
        assert row["min_weight"] == 0.25
        assert row["setting_error"] > 0.1
        torch.testing.assert_close(old, net(x["joint"][0]), rtol=0, atol=0)
        propagation(net, x, data, row, False)
        assert row["max_four_joint"] < 1e-12 and row["max_four_third"] > 0.001


def test_projection_preserves_the_binary_support():
    with installed(), torch.random.fork_rng():
        torch.manual_seed(71)
        task = TASKS["conditional_open"]
        net = model(task, 32, kind="quadratic").double()
        x = task.batches(12, 6)
        with torch.no_grad():
            for p in net.parameters():
                p.normal_(std=0.02)
        t = net.attention.net
        p = torch.linspace(0.1, 2, 24, dtype=torch.double).reshape(-1, 1)
        c = torch.tensor([D, -D, 0.95, 0] * 6, dtype=torch.double).reshape(-1, 1)
        y = t.rate(p, c)
        data, row = {}, {}
        propagation(net, x, data, row, True)
        assert row["gap_projected_joint"] > 0
        assert torch.equal(t.rate(p, c), y)
        project(net)
        z = t.rate(p, c)
        torch.testing.assert_close(z[abs(c) == D], y[abs(c) == D], rtol=0, atol=1e-14)
        assert (z[abs(c) != D] - y[abs(c) != D]).abs().min() > 0
