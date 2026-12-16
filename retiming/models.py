"""A trainable per-token displacement and a controller that reads only the current clock."""

import math

import torch
from torch import nn

from planar.models import Field


class Kick(Field):
    def __init__(self, task, width, shifted=False):
        super().__init__(task, width, "drift")
        self.kick = nn.Parameter(torch.zeros(2, 2))
        self.register_buffer("half_turn", torch.tensor(int(shifted)))

    def _motion(self, x):
        cmd = x[..., 2].long()
        t = x[..., 4:]
        step = (self.base + self.offset)[cmd] * t + self.kick[cmd] * (t > 0)
        count = (t[..., 0] > 0).long().cumsum(1)
        return x[:, 0:1, :2] + step.cumsum(1), count * self.half_turn

    def states(self, x):
        z, turns = self._motion(x)
        return z + torch.stack((0.5 * turns.to(z), torch.zeros_like(z[..., 1])), -1)

    def path(self, x):
        z, turns = self._motion(x)
        arg = math.tau * torch.cat((z, z.sum(-1, keepdim=True)), -1)
        c, s = (2 * self.sensor).unbind(-1)
        terms = c * arg.cos() + s * arg.sin()
        # Evaluate a half-turn on the first coordinate by parity. This preserves exact
        # training equivalence at even counts, including gradients at identical weights.
        sign = 1 - 2 * (turns % 2)
        return (terms[..., 1] + sign * (terms[..., 0] + terms[..., 2])).unsqueeze(-1)


class Duration(nn.Module):
    def __init__(self):
        super().__init__()
        self.coef = nn.Parameter(torch.zeros(2, 4, 2))

    def path(self, x):
        t = x[..., 4]
        w = 4 * math.tau * t
        features = torch.stack((torch.ones_like(t), t, w.cos(), w.sin()), -1)
        return (features[..., None] * self.coef[x[..., 2].long()]).sum(-2)


def clock(task, width):
    """Use the same context-enabled Field and replace its entire network before training."""
    model = Field(task, width, "swiglu")
    model.controller = Duration()
    return model
