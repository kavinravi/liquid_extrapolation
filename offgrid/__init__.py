"""Two or four evaluations of a fixed hidden transition at an unfamiliar interval."""

import torch
from torch import nn
from torch.nn import functional as F

from fractional import interpolate
from retime import TimedGRU

RULES = ("newton2", "staged2", "newton4", "staged4")


def advance(delta, h, t, rule):
    """Return the updated hidden state and the number of batched residual evaluations."""
    if rule not in RULES or not ((t >= 0) & (t <= 2)).all():
        raise ValueError("Expected a supported rule and step in [0,2]")
    d1 = delta(h)
    short = t < 1
    fourth = rule.endswith("4") and not short.all()
    newton = rule.startswith("newton")
    if newton or fourth:
        d2 = delta(h + d1)
    if not fourth or short.any():
        if newton:
            low = interpolate(h, t, d1, d2)
        else:
            low = h + (t / 2) * (d1 + delta(h + (t - 1) * d1))
        if not fourth:
            return low, 2
    if newton:
        d3 = delta(h + d1 + d2)
        d4 = delta(h + d1 + d2 + d3)
        coeff = t * (t - 1) * (t - 2) * (t - 3) / 24
        high = interpolate(h, t, d1, d2, d3) + coeff * (d4 - 3 * d3 + 3 * d2 - d1)
    else:
        d3 = delta(interpolate(h, t - 2, d1, d2))
        r = (t - 2) * (5 - t) / 2
        z = h + (t - 1) * d1 + ((t - 1) / (7 - t)) * (r * (d2 - d1) + (d3 - d1))
        d4 = delta(z)
        a, b = t * (7 - t) / 12, t * (t - 1) / 12
        high = h + t * d1 + a * (d4 - d1) + b * ((d2 - d1) + (d3 - d1))
    if short.any():
        return torch.where(short, low, high), 4 if newton else 5
    return high, 4


class Intervals(nn.Module):
    """Use the original one-step equations of the three fixed-grid cells."""

    def __init__(self, cell, rule):
        super().__init__()
        self.cell, self.rule, self.calls = cell, rule, 0

    def forward(self, x, dt):
        h = torch.zeros_like(x[:, 0])
        if isinstance(self.cell, TimedGRU):
            g = self.cell.gru
            x = F.linear(x, g.weight_ih_l0, g.bias_ih_l0)
        elif self.cell.mode == "affine":
            x = self.cell.map(x)
        states = []
        for token, t in zip(x.unbind(1), dt.unbind(1), strict=True):

            def delta(at):
                if isinstance(self.cell, TimedGRU):
                    r, z, n = token.chunk(3, -1)
                    p, q, b = F.linear(at, g.weight_hh_l0, g.bias_hh_l0).chunk(3, -1)
                    target = torch.tanh(n + (r + p).sigmoid() * b)
                    return (-(z + q)).sigmoid() * (target - at)
                params = (
                    self.cell.map(torch.cat((token, at), -1))
                    if self.cell.mode == "liquid"
                    else token
                )
                rate, value = params.chunk(2, -1)
                return -torch.expm1(-F.softplus(rate)) * (value.tanh() - at)

            h, calls = advance(delta, h, t, self.rule)
            self.calls += calls * len(h)
            states.append(h)
        return torch.stack(states, dim=1)
