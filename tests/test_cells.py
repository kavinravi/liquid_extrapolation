import json

import pytest
import torch

from extension.composition import encode, model as original
from src.pilot import ROOT
from supplement.cells import model

ARMS = json.loads((ROOT / "configs/cells.json").read_text())["arms"]
CFG = {"width": 64, "task": "permutation"}
torch.set_num_threads(1)


@pytest.mark.parametrize("arm", ARMS)
def test_update(arm):
    torch.manual_seed(401)
    net = model(arm, CFG)
    x, y = encode("permutation", torch.tensor([4, 2]), torch.randint(3, (2, 12)))
    pred = net(x)
    assert pred.shape == (*y.shape, 5)
    torch.testing.assert_close(net(x[:1, :7]), pred[:1, :7], atol=1e-5, rtol=1e-5)
    assert abs(sum(p.numel() for p in net.parameters()) / 85000 - 1) < 0.025
    pred.mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    if arm.startswith("win"):
        width = int(arm[3])
        torch.testing.assert_close(
            net.encode(x)[:, -1], net.encode(x[:, -(2 * width - 1) :])[:, -1]
        )


@pytest.mark.parametrize("kind", ["gru", "cfc"])
def test_same_weights_and_window_limit(kind):
    x, _ = encode("permutation", torch.tensor([1, 2]), torch.randint(3, (2, 10)))
    torch.manual_seed(443)
    net = model("win2_" + kind, CFG)
    torch.manual_seed(443)
    old = original("token_" + kind, CFG)
    for name, p in old.state_dict().items():
        assert torch.equal(p, net.state_dict()[name])
    net.span = x.shape[1]
    torch.testing.assert_close(net(x), old(x), rtol=0, atol=0)
