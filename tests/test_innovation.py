import math

import pytest
import torch

from evidence import generate
from harness import TASKS
from innovation import DRIVEN, ORDINARY, model, multiplier, rotation
from sensor import installed


@pytest.mark.parametrize("vertices", [0, 3, 8, 32, 128])
def test_rotations_and_chords(vertices):
    with torch.random.fork_rng():
        torch.manual_seed(14)
        a = torch.randn(2, 4, 2, dtype=torch.double) * 3
        d = torch.rand_like(a)
        s = torch.complex(*multiplier(a, vertices))
        assert s.abs().max() <= 1 + 1e-15
        if vertices:
            step = math.tau / vertices
            left = (a / step).floor()
            w = a / step - left
            torch.testing.assert_close(
                s, (1 - w) * torch.exp(1j * step * left) + w * torch.exp(1j * step * (left + 1))
            )
        else:
            torch.testing.assert_close(s, torch.exp(1j * a))
            torch.testing.assert_close(rotation(a, torch.ones_like(d)), a.cumsum(1).sin())
        product = s * d
        for i in range(4):
            z = product[:, : i + 1].prod(1) + sum(
                s[:, j] * (1 - d[:, j]) * product[:, j + 1 : i + 1].prod(1) for j in range(i + 1)
            )
            torch.testing.assert_close(rotation(a, d, vertices)[:, i], z.imag)
        assert torch.autograd.gradcheck(
            lambda v, t: rotation(v, t, vertices), (a.requires_grad_(), d.requires_grad_())
        )


def test_signed_layers_share_all_parameters_and_ignore_unscaled_measurement():
    with installed(), torch.random.fork_rng():
        x = torch.from_numpy(generate("turn", 37, 3, "id")[0]).double()
        other = x.clone()
        other[..., 4] += 10
        states = []
        for kind in DRIVEN:
            torch.manual_seed(23)
            net = model(TASKS["evidence_turn"], 16, kind=kind).double()
            torch.testing.assert_close(net(other), net(x), atol=0, rtol=0)
            states.append(net.state_dict())
        for other in states[1:]:
            torch.testing.assert_close(other, states[0], atol=0, rtol=0)
        for kind, vertices in (("linear", 8), ("disk", 1), ("disk", 3.5), ("other", 0)):
            with pytest.raises(ValueError):
                model(TASKS["evidence_turn"], 16, kind=kind, vertices=vertices)


@pytest.mark.parametrize("kind", [*ORDINARY, *DRIVEN, "direct_disk"])
def test_causality_and_training(kind):
    with installed(), torch.random.fork_rng():
        torch.manual_seed(307)
        x = torch.from_numpy(generate("turn", 37, 4, "id")[0])
        net = model(TASKS["evidence_turn"], 16, kind=kind)
        y = net(x)
        torch.testing.assert_close(y[:, :5], net(x[:, :5]), atol=1e-6, rtol=1e-5)
        assert y.shape == (4, 16, 1)
        y.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
