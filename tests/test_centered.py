import numpy as np
import pytest
import torch

from centered import Centered
from keyed import LOOKUP, commands, episodes
from keyed.models import Retrieve


@pytest.mark.parametrize("lam", [0.25, 1.0, 4.0])
def test_two_heads(lam):
    x = torch.from_numpy(episodes(np.random.default_rng(2231), 40, True)).double()
    net = Centered(torch.nn.Identity(), lam).double()
    base = Retrieve(torch.nn.Identity()).double()
    torch.testing.assert_close(net(x), base(x))
    probe = torch.randn_like(base(x))
    for m in (net, base):
        (probe * m(x)).sum().backward()
    torch.testing.assert_close(net.score.grad, base.score.grad)
    with torch.no_grad():
        net.score.copy_(
            torch.eye(4, dtype=torch.double)[LOOKUP] * ((1 + lam) * np.log1p(4 / lam) / 32)
        )
        expected = torch.from_numpy(commands(x.numpy()))
        torch.testing.assert_close(net(x), expected, atol=1e-15, rtol=0)
        net.score.copy_(0.1 * torch.randn(4, 4))
        v = x[:, :4, 4:]
        q = x[:, 4:, :4]
        logits = (q @ (32 / (1 + lam) * net.score)) @ x[:, :4, :4].transpose(1, 2)
        a = logits.softmax(-1) @ v[..., :1]
        b = torch.zeros_like(logits).softmax(-1) @ v[..., :1]
        torch.testing.assert_close(net.read(x)[:, 4:], ((1 + lam) * a - lam * b) * x[:, 4:, -2:-1])
        torch.testing.assert_close(net.read(x[:, :3]), torch.zeros_like(x[:, :3, :1]))
        net.score.copy_(2 * torch.eye(4))
        assert net.weights().min() < 0
