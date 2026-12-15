import math

import pytest
import torch

from driven import Driven, radial
from harness import get_task
from resonance import installed, law, simulate


@pytest.mark.parametrize("kind", ["free", "damped", "linear", "common", "radial", "liquid", "gru"])
def test_preserves_rest_and_sign(kind):
    with installed():
        t = get_task("kick_linear")
        net = Driven(t, 12, kind=kind).double()
        x = t.batches(415, 12)["id"][0].double()
    z = x.clone()
    z[..., 0] = 0
    assert not net(z).any()
    z[..., 0] = -x[..., 0]
    y = net(x)
    torch.testing.assert_close(net(z), -y, rtol=0, atol=0)
    y.square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_exact_rotation_and_subdivision():
    d, g, eta = law(6745, True)
    a = -math.log(d) / 2
    b = a * eta / (1 - d)
    x = torch.randn(16, 19, 3, dtype=torch.double)
    x[..., 1] = (x[..., 1] > 0).double()
    zeros = torch.zeros(16, dtype=torch.double)

    def move(q, v, s, t):
        angle = math.pi * t / 2
        return radial(
            q,
            v,
            math.exp(-a * t),
            math.cos(angle),
            math.sin(angle),
            s,
            -b * math.expm1(-2 * a * t) / a,
        )

    output = []
    q = v = zeros
    for z in x.unbind(1):
        u, m, _ = z.unbind(-1)
        s = (g / d) ** (m - 0.5)
        old = move(q, v, s, 1)
        q, v = move(*move(q, v, s, 0.37), s, 0.63)
        torch.testing.assert_close((q, v), old, rtol=1e-12, atol=1e-13)
        q = q + u
        output.append(q)
    torch.testing.assert_close(
        torch.stack(output, 1), simulate(x, d, g, eta).squeeze(-1), rtol=1e-11, atol=1e-13
    )


def test_mode_conditioning_and_unrestricted_input():
    with installed():
        t = get_task("kick_nonlinear")
        x = t.batches(331, 12)["id"][0].double()
        with pytest.raises(ValueError, match="conditioning"):
            Driven(t, 12, kind="linear", conditioning="none")
    net = Driven(t, 12, kind="linear", conditioning="mode").double()
    y = x.clone()
    y[..., 0] *= 2
    torch.testing.assert_close(net(y), 2 * net(x))
    net = Driven(t, 12, kind="linear", conditioning="raw").double()
    y[..., 0] = 0
    assert net(y).abs().sum() > 0
