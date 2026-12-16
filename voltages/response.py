"""Estimate a short response model from the observed history, then propagate it."""

import math

import torch
from torch import nn

from contexts import COUNT, META, Prompt

TIMES = (0.5, 2.0, 8.0, 32.0)
FEATURES = len(TIMES) + 2


def changes(history, query, times):
    """Instantaneous jump, integrated input, and differences in four relaxing responses."""
    u = torch.cat((history[..., :1], query[..., :1]), 1)
    dt = 8 * torch.cat((history[..., 3:], query[..., -1:]), 1)
    g = -torch.expm1(-dt / times)
    value = u[:, 0]
    states = []
    for drive, gate in zip(u.unbind(1), g.unbind(1), strict=True):
        value = value + gate * (drive - value)
        states.append(value)
    state = torch.stack(states, 1)
    delta = u[:, COUNT:] - u[:, COUNT - 1 : COUNT]
    area = (u[:, COUNT:] * dt[:, COUNT:]).cumsum(1) / 16
    return torch.cat((delta, area, state[:, COUNT:] - state[:, COUNT - 1 : COUNT]), -1)


class Response(nn.Module):
    def __init__(self, task, width, *, spec, rule="fixed", blind=False):
        super().__init__()
        if rule not in ("fixed", "moving", "learned") or (
            rule == "moving" and spec == "mlp"
        ):
            raise ValueError("Invalid response parameterization")
        self.rule, self.blind = rule, blind
        self.register_buffer("times", torch.tensor(TIMES))
        out = FEATURES + (len(TIMES) if rule == "learned" else 0)
        if spec == "mlp":
            self.encoder = nn.Sequential(
                nn.Flatten(1),
                nn.Linear(4 * COUNT, 3 * width),
                nn.SiLU(),
                nn.Linear(3 * width, 3 * width),
                nn.SiLU(),
                nn.Linear(3 * width, out),
            )
        else:
            # Draw the readout before the choice of cell changes the RNG position.
            head = nn.Linear(width, out)
            self.encoder = Prompt(task, width, spec=spec, blind=blind)
            self.encoder.net.head[-1] = head

    def forward(self, x):
        past = x[:, 0, :META].reshape(len(x), COUNT, 4)
        query = x[..., META:]
        times = self.times
        if self.rule == "moving":
            coef = self.encoder(x)
        else:
            r = past[..., 2:3]
            h = torch.cat(
                (
                    past[..., :2],
                    torch.zeros_like(r) if self.blind else r,
                    past[..., 3:],
                ),
                -1,
            )
            if isinstance(self.encoder, Prompt):
                token = torch.cat((h[..., :3], torch.ones_like(r), h[..., 3:]), -1)
                coef = self.encoder.net(token)[:, -1:]
            else:
                coef = self.encoder(h)[:, None]
            if self.rule == "learned":
                times = times * torch.exp(math.log(4) * coef[..., FEATURES:].tanh())
                coef = coef[..., :FEATURES]
        return (coef * changes(past, query, times)).sum(-1, keepdim=True)
