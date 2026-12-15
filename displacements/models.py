"""Dissipative rotations, signed reads and controls sharing the same command interface."""

import torch
from torch import nn

from centered import Centered
from keyed import SIZE
from keyed.models import Retrieve
from recall import model as basic
from . import Pulses


class Damped(nn.Module):
    def __init__(self, rule):
        super().__init__()
        self.raw = nn.Parameter(0.07 * torch.randn(2, 1))
        self.rate = nn.Parameter(torch.zeros(()))
        self.rule = rule

    def forward(self, x):
        c, t = x.chunk(2, -1)
        w, g = self.raw.unbind()
        d = 1e-5 + 0.12 * (6 * self.rate - 1.1).sigmoid()
        decay = torch.exp(-d * t)
        base = (1 + 2 * w) * t
        slope = -(0.65 + 4 * g) * torch.expm1(-2 * d * t) / (2 * d)

        def evolve(angles):
            q = v = torch.zeros_like(c[:, 0])
            path = []
            for i, (u, h) in enumerate(zip(c.unbind(1), decay.unbind(1), strict=True)):
                e = q - u
                theta = (
                    angles[:, i] if angles is not None else base[:, i] + slope[:, i] * (e**2 + v**2)
                )
                a, b = h * theta.cos(), h * theta.sin()
                q, v = u + a * e - b * v, b * e + a * v
                path.append(torch.cat((q, v), -1))
            return torch.stack(path, 1)

        if self.rule == "energy":
            return evolve(None)[..., :1]
        first = evolve(base + slope * c.square())
        prior = torch.cat((torch.zeros_like(first[:, :1]), first[:, :-1]), 1)
        q, v = prior.chunk(2, -1)
        return evolve(base + slope * ((q - c) ** 2 + v**2))[..., :1]


class AfterDictionary(nn.Module):
    def __init__(self, motion):
        super().__init__()
        self.motion = motion

    def forward(self, x):
        # The dictionary has no elapsed time. Direct rotations remain at zero there.
        z = torch.zeros_like(x[:, :SIZE, :1])
        return z if x.size(1) <= SIZE else torch.cat((z, self.motion(x[:, SIZE:])), 1)


def model(task, width, *, kind, read="centered", rule="energy"):
    if not isinstance(task, Pulses):
        raise ValueError("Expected pulse histories")
    if kind == "damped":
        if rule not in ("energy", "scan") or read not in ("soft", "centered"):
            raise ValueError("Unexpected damping control")
        net = Retrieve(Damped(rule))
    else:
        net = basic(task, width, kind=kind, rule=rule, read="soft" if read == "centered" else read)
    if kind in ("single", "basis", "damped"):
        net.net = AfterDictionary(net.net)
    return Centered(net.net, 0.25) if read == "centered" else net
