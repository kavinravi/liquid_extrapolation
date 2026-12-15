"""Feedback integrators with one or two field evaluations within each command."""

import torch
from torch import nn
from torch.nn import functional as F

from extension.structured import StateReadout


class Feedback(nn.Module):
    def __init__(self, network, method):
        super().__init__()
        if method not in ("midpoint", "halves", "field"):
            raise ValueError("Expected a two-evaluation solver")
        self.network, self.method = network, method

    def step(self, x, base, at, dt):
        raw = self.network(torch.cat((x, at), -1))
        if self.method == "field":
            return base + dt * 2 * (raw / 2).tanh()
        rate, target = raw.chunk(2, -1)
        return base - torch.expm1(-dt * F.softplus(rate)) * (target.tanh() - base)

    def forward(self, x, dt):
        h = torch.zeros_like(x[:, 0])
        states = []
        for u, t in zip(x.unbind(1), dt.unbind(1), strict=True):
            half = self.step(u, h, h, t / 2)
            if self.method == "halves":
                h = self.step(u, half, half, t / 2)
            else:
                h = self.step(u, h, half, t)
            states.append(h)
        return torch.stack(states, 1)


def feedback(task, width, *, method="midpoint", local=False):
    if task.family not in ("structured", "paths"):
        raise ValueError("Expected a control-only task")
    net = StateReadout(("local" if local else "linear") + "_liquid", width)
    if method != "frozen":
        network = net.cell.map
        if method == "field":
            network = nn.Sequential(
                nn.Linear(2 * width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width)
            )
        net.cell = Feedback(network, method)
    return net
