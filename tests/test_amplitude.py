import math

import pytest
import torch

from amplitude import Free, Turn
from resonance import Oscillator, Switched


@pytest.mark.parametrize("model,base", [(Free, Switched), (Turn, Oscillator)])
def test_same_start_and_zero_limit(model, base):
    x = torch.rand(8, 7, 3, dtype=torch.double)
    x[..., 1].round_()
    new = model(None, 32, rate=8).double()
    old = base(None, 32, nonlinear=True).double()
    old.load_state_dict(new.state_dict())
    torch.testing.assert_close(new(x), old(x), atol=1e-13, rtol=1e-13)
    new(x).square().sum().backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in new.parameters())
    with torch.no_grad():
        if model is Turn:
            new.eta.fill_(-math.sqrt(2 / (1 + math.e)) / 8)
        else:
            new.scale.fill_(-math.exp(-0.5) / 8)
    linear = base(None, 32, nonlinear=False).double()
    linear.load_state_dict(new.state_dict(), strict=False)
    torch.testing.assert_close(new(x), linear(x), atol=1e-13, rtol=1e-13)
