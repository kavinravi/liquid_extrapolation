"""Composition controls and exactly integrated latent dynamics."""

import math

import torch
from torch import nn

from extension.flow import PathModel, STEP

from . import OrbitTask, SCALE


def integral(v, t, rate):
    """Change of angle in turns and integrals of cos and sin along the trajectory."""
    z = rate * t
    a = math.pi * v
    p, q = a.sin(), a.cos()
    change = (-z).expm1()
    delta = torch.atan2(change * p * q, 1 + change * p.square())
    small = z.abs() < 1e-4
    safe = torch.where(small, 1.0, z)
    # Avoid cancellation near a repelling circle for the larger positive exponents.
    log = torch.where(
        z > 0.5,
        (q.square() + (-2 * z).exp() * p.square()).log(),
        torch.log1p((-2 * z).expm1() * p.square()),
    )
    s = 2 * p * q
    c = q.square() - p.square()
    C = torch.where(small, c + z * s.square() * (0.5 - z * c / 3), 1 + log / safe)
    S = torch.where(
        small, s * (1 - z * c / 2 + z.square() * (c.square() - s.square()) / 6), -2 * delta / safe
    )
    return delta / math.pi, t * C, t * S


class Chart(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in ("single", "periodic", "relax", "speed", "joint"):
            raise ValueError(kind)
        self.kind = kind
        self.register_buffer("j", torch.arange(1.0, 5.0))
        self.raw = nn.Parameter(torch.zeros(1 if kind == "single" else 3, 4, 2))
        if kind in ("relax", "joint", "speed"):
            self.offset = nn.Parameter(torch.zeros(()))
        if kind in ("relax", "joint"):
            self.rate = nn.Parameter(torch.zeros(()))
        if kind in ("speed", "joint"):
            self.speed = nn.Parameter(torch.zeros(2))

    def wave(self, w, x):
        p = math.tau * x * self.j
        return (p.cos() * w[:, 0] + p.sin() * w[:, 1]).sum(-1, keepdim=True)

    def difference(self, w, x, h):
        # Reduce each phase first so a complete turn gives an exact zero, even in float32.
        step = h * self.j
        half = math.pi * (step - step.round())
        mid = math.tau * x * self.j + half
        return (2 * half.sin() * (mid.sin() * w[:, 0] - mid.cos() * w[:, 1])).sum(-1, keepdim=True)

    def forward(self, xy, t):
        x, y = xy.split(1, -1)
        coef = self.raw / self.j[:, None]
        if self.kind == "single":
            return torch.cat((torch.zeros_like(t), self.difference(coef[0], x, t)), -1)
        a, b, c = coef.unbind()
        y1 = y + self.wave(a, x)
        u = x + self.wave(b, y1)
        if self.kind == "periodic":
            du, dv = t, 0.0
        else:
            du = t * (1 + self.offset)
            v = y1 + self.wave(c, u)
            if self.kind == "speed":
                dv = 0.0
                C, S = t * (math.tau * v).cos(), t * (math.tau * v).sin()
            else:
                dv, C, S = integral(v, t, 1.6 * torch.tanh(4 * self.rate))
            if self.kind != "relax":
                du = du + self.speed[0] * C + self.speed[1] * S
        dy1 = dv + self.difference(c, u, du)
        dx = du + self.difference(b, y1, dy1)
        dy = dy1 + self.difference(a, x, dx)
        return torch.cat((dx - t, dy), -1)


def periodic(x):
    p = math.tau * x
    return torch.cat((p.cos(), p.sin()), -1)


def features(x, t):
    return torch.cat((periodic(x), periodic(t), t), -1)


def network(count, width):
    return nn.Sequential(
        nn.Linear(count, 2 * width),
        nn.SiLU(),
        nn.Linear(2 * width, 2 * width),
        nn.SiLU(),
        nn.Linear(2 * width, 2),
    )


class Field(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = network(4, width)

    def forward(self, x, t):
        ref = x.new_tensor([1.0, 0.0])
        h = t / 4
        y = x
        displacement = torch.zeros_like(x)
        for _ in range(4):
            v = ref + self.net(periodic(y)) / SCALE
            step = self.net(periodic(y + 0.5 * h * v)) * h / SCALE
            displacement = displacement + step
            y = y + h * ref + step
        return displacement


class Predictor(nn.Module):
    def __init__(self, task, width, kind):
        super().__init__()
        if not isinstance(task, OrbitTask):
            raise ValueError("Expected an orbit task")
        self.kind = kind
        self.token = kind in ("swiglu", "gru", "liquid", "cfc")
        if self.token:
            self.net = PathModel("token_" + kind, width, features=7, outputs=2)
        elif kind in ("direct", "consistent"):
            self.net = network(7, width)
        elif kind == "field":
            self.net = Field(width)
        else:
            self.net = Chart(kind)

    def main(self, x, t):
        if self.token:
            return t * self.net(torch.cat((periodic(x), periodic(t), STEP * t), -1))
        if self.kind in ("direct", "consistent"):
            return t * self.net(features(x, t))
        return SCALE * self.net(x, t)

    def forward(self, inputs):
        x, u, w, t = inputs.split((2, 1, 1, 1), -1)
        value = self.main(x, t)
        penalty = torch.zeros_like(value)
        if self.kind == "consistent" and self.training:
            first = self.main(x, u)
            y = x + u * x.new_tensor([1.0, 0.0]) + first / SCALE
            penalty = self.main(x, u + w) - first - self.main(y, w)
        return torch.cat((value, penalty), -1)
