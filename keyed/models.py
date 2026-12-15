"""Learn a memory read from position loss, then predict without observing the state."""

import torch
from torch import nn
from torch.nn import functional as F

from extension.flow import PathModel
from harness.models import _TimedCell
from phase.models import Cell, Direct, RULES
from . import Recall, SIZE


def stretch(x, y, b):
    """Multiply the horizontal axis by (1+bP), preserving radius. No polar singularity."""
    p = x.square() + y.square()
    a = 1 + b * p
    s = torch.rsqrt(1 + b * (1 + a) * x.square())
    return a * x * s, y * s


class Motion(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape
        self.raw = nn.Parameter(0.07 * torch.randn(2))
        if shape == "warp":
            self.geometry = nn.Parameter(torch.zeros(4))
        elif shape == "flex":
            self.extra = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1))
        else:
            raise ValueError(shape)

    def forward(self, x):
        q = v = x.new_zeros((len(x), 1))
        w, g = 1 + 2 * self.raw[0], 0.65 + 4 * self.raw[1]
        warp = self.shape == "warp"
        if warp:
            eta, beta, decay, saturation = F.softplus(3 * self.geometry).unbind()
        out = []
        for row in x.unbind(1):
            c, dt = row.chunk(2, -1)
            u = q - c
            if warp:
                u = u * torch.sqrt(1 + eta * u.square())
            p = u.square() + v.square()
            if warp:
                b = beta / (1 + decay * p)
                u, v = stretch(u, v, b)
                speed = w + g * p / (1 + saturation * p)
            else:
                speed = w + g * p + self.extra(p)
            angle = dt * speed
            a, s = angle.cos(), angle.sin()
            u, v = a * u - s * v, s * u + a * v
            if warp:
                u, v = stretch(u, v, -b / (1 + b * p))
                u = u * torch.sqrt(2 / (1 + torch.sqrt(1 + 4 * eta * u.square())))
            q = c + u
            out.append(q)
        return torch.stack(out, 1)


class Retrieve(nn.Module):
    def __init__(self, net, *, fourier=False):
        super().__init__()
        self.score = nn.Parameter(torch.zeros(SIZE, SIZE))
        self.net = net
        if fourier:
            self.register_buffer("omega", torch.linspace(0.75, 2.5, 8))

    def read(self, x):
        if x.size(1) <= SIZE:
            return torch.zeros_like(x[..., :1])
        keys = x[:, :SIZE, :SIZE]
        query = x[:, SIZE:, :SIZE]
        logits = (query @ (32 * self.score)) @ keys.transpose(1, 2)
        amp = logits.softmax(-1) @ x[:, :SIZE, SIZE : SIZE + 1]
        return torch.cat((torch.zeros_like(x[:, :SIZE, :1]), amp * x[:, SIZE:, -2:-1]), 1)

    def forward(self, x):
        c, dt = self.read(x), x[..., -1:]
        inputs = [c, dt]
        if hasattr(self, "omega"):
            phase = dt.cumsum(1) * self.omega
            inputs = [c, phase.cos(), phase.sin(), dt]
        return self.net(torch.cat(inputs, -1))


def model(task, width, *, kind, rule=None):
    if not isinstance(task, Recall):
        raise ValueError("Expected a keyed oscillator")
    if kind.startswith("raw_"):
        return PathModel("token_" + kind[4:], width, features=task.input_dim)
    if kind in ("flex", "warp"):
        net = Motion(kind)
    elif kind == "hybrid":
        net = PathModel("token_swiglu", width, features=2)
        net.cell = _TimedCell(Cell(width, rule=rule))
    elif kind in ("single", "rational", "bank"):
        if rule not in RULES:
            raise ValueError(rule)
        net = Direct(task, width, rule=rule, bank=kind == "bank", saturate=kind == "rational")
    elif kind.startswith("fourier_"):
        return Retrieve(PathModel("token_" + kind[8:], width, features=18), fourier=True)
    else:
        net = PathModel("token_" + kind, width, features=2)
    return Retrieve(net)
