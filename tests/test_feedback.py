import torch
import pytest

from study.models import FEEDBACK, Hybrid, SplitCoefficients
from src.tasks import generate


@pytest.mark.parametrize("mode", FEEDBACK)
def test_factorial_derivatives(mode):
    torch.manual_seed(8)
    module = SplitCoefficients(8, mode)
    x = torch.randn(3, 16, requires_grad=True)
    rate, value = module(x).chunk(2, -1)
    for branch, expected in [
        (rate, mode in ("split_rate", "split_both")),
        (value, mode in ("split_value", "split_both")),
    ]:
        grad = torch.autograd.grad(branch.sum(), x, retain_graph=True)[0]
        assert grad[:, :8].abs().sum() > 0
        assert bool(grad[:, 8:].abs().sum() > 0) == expected
    data, _ = generate("switching", "dt2", 5, 13)
    net = Hybrid("switching", mode, 64)
    assert sum(p.numel() for p in net.parameters()) == 84033
    out = net(data)
    torch.testing.assert_close(out[:, :8], net(data[:, :8]))
    out.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


@pytest.mark.parametrize("base", ("affine", "liquid"))
def test_clock_suppression_is_direct_only(base):
    x, _ = generate("switching", "dt2", 5, 13)
    m = Hybrid("switching", base, 16)
    c = Hybrid("switching", base + "_const", 16)
    c.load_state_dict(m.state_dict())
    assert not torch.allclose(m(x), c(x))
    x[:, :, -1] = 0.25
    torch.testing.assert_close(m(x), c(x), rtol=0, atol=0)
