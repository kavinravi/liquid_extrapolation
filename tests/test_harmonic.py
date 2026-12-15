import json

import pytest
import torch

from feature import installed
from harmonic import Cosine, Observation, model
from harness import TASKS
from harness.runner import initialize
from scripts.feature_scores import grid
from src.pilot import ROOT


@pytest.mark.parametrize("law", ("wave", "radial"))
def test_characteristic_function_and_derivative(law):
    torch.manual_seed(309)
    net = Cosine(8, law == "wave", False).double()
    with torch.no_grad():
        net.features.weight[0] = 0
        net.features.weight[1] = torch.tensor([2.0, -0.7])
    x, w, _ = grid(law, 128)
    y = net(x).flatten() @ torch.from_numpy(w)
    assert abs(float(y.detach())) < 1e-12
    y.backward()
    for p in net.parameters():
        assert p.grad.abs().max() < 1e-11
    assert torch.autograd.gradcheck(net, (x[:4].requires_grad_(),))


@pytest.mark.parametrize("kind,large", (("stein", False), ("stein", True), ("cosine", False)))
def test_offset_only(kind, large):
    torch.manual_seed(84)
    z = Observation(32, kind, True, large, False, False)
    torch.manual_seed(84)
    w = Observation(32, kind, True, large, True, False)
    x = torch.rand(5, 6, 2)
    torch.testing.assert_close(z(x), w(x), rtol=0, atol=0)
    w(x).sum().backward()
    assert w.intercept.grad == 30
    with torch.no_grad():
        w.intercept.fill_(0.125)
    torch.testing.assert_close(w(x) - z(x), torch.full((5, 6, 1), 0.125))


def test_shape_and_basis():
    cfg = json.loads((ROOT / "configs/harmonic_pilot.json").read_text())
    with installed():
        task = TASKS["feature_wave"]
        x, _ = task.batches(1213, 2)["id"]
        for m in ("cosine", "fixed_cosine", "late_cosine", "linear_cosine"):
            net = initialize(task, cfg["models"][m], 32, 27862, "cpu")
            assert net.score.net.features.weight.requires_grad == (m != "fixed_cosine")
            out = net(x)
            assert out.shape == (*x.shape[:2], 1)
            torch.testing.assert_close(out[:, :8], net(x[:, :8]))
        with pytest.raises(ValueError):
            model(task, 32, kind="raw", free=True)
        with pytest.raises(ValueError):
            model(task, 32, kind="cosine", large=True)
