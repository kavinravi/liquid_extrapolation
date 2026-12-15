"""Change the dependence on noisy context and on the state at the start of each hold."""

import torch
from torch import nn

from extension.flow import PathModel
from harness.models import _TimedCell
from keyed import SIZE
from keyed.models import Retrieve
from phase.models import Cell, energy, integrate
from routing import Projected
from . import Setting


class Conditional(nn.Module):
    def __init__(self, kind, rule):
        super().__init__()
        if kind not in ("constant", "line", "basis", "quadratic", "mlp", "pooled"):
            raise ValueError(kind)
        if rule not in ("input", "scan", "energy", "four"):
            raise ValueError(rule)
        self.rule = rule
        self.kind = kind
        if kind == "mlp":
            self.extra = nn.Sequential(nn.Linear(2, 24), nn.SiLU(), nn.Linear(24, 1))
            nn.init.zeros_(self.extra[-1].weight)
            nn.init.zeros_(self.extra[-1].bias)
        else:
            deg = {"pooled": 1, "quadratic": 3}.get(kind, 2)
            self.linear = nn.Parameter(torch.zeros(deg, 1 if kind == "constant" else 2))
            if kind in ("basis", "quadratic", "pooled"):
                self.register_buffer("knots", torch.linspace(-0.2, 3, 17))
                self.extra = nn.Parameter(torch.zeros(deg, len(self.knots)))

    def rate(self, p, c):
        base = 1.1 + 0.35 * p if self.kind != "constant" else 1.1 + 0 * p
        if self.kind == "mlp":
            return base + self.extra(torch.cat((p, c), -1))
        rows = self.linear[:, 0]
        if self.linear.shape[1] == 2:
            rows = rows + p * self.linear[:, 1]
        if hasattr(self, "knots"):
            rows = rows + torch.exp(-((p - self.knots) / 0.27).square()) @ self.extra.T
        if len(self.linear) == 1:
            return base + 2 * rows
        w = rows[..., 0:1] + c * rows[..., 1:2]
        if len(self.linear) == 3:
            w = w + c.square() * rows[..., 2:3]
        return base + 2 * w

    def forward(self, x):
        u, c, dt = x.chunk(3, -1)
        if self.rule != "energy":
            p = u.square()
            count = {"input": 1, "scan": 2, "four": 4}[self.rule]
            for j in range(count):
                rate = self.rate(p, c)
                state = integrate(u, rate, torch.zeros_like(rate), dt, "input")
                if j + 1 < count:
                    previous = torch.cat((torch.zeros_like(state[:, :1]), state[:, :-1]), 1)
                    p = energy(previous, u)
            return state[..., :1]
        q = v = torch.zeros_like(u[:, 0])
        path = []
        for a, b, h in zip(u.unbind(1), c.unbind(1), dt.unbind(1), strict=True):
            offset = q - a
            angle = self.rate(offset.square() + v.square(), b) * h
            co, si = angle.cos(), angle.sin()
            q, v = a + offset * co - v * si, v * co + offset * si
            path.append(q)
        return torch.stack(path, 1)


class Forecast(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention

    def forward(self, x):
        if x.size(1) <= SIZE:
            return torch.zeros_like(x[..., :1])
        c = self.attention.read(x)
        controls = torch.cat((x[..., SIZE + 1 : SIZE + 2], c, x[..., -1:]), -1)
        y = self.attention.net(controls[:, SIZE:])
        return torch.cat((torch.zeros_like(c[:, :SIZE]), y), 1)


def model(task, width, *, kind, rule="energy", soft=False):
    if not isinstance(task, Setting):
        raise ValueError("Expected a setting task")
    if kind.startswith("raw_"):
        return PathModel("token_" + kind[4:], width, features=task.input_dim)
    if kind == "hybrid":
        if rule not in ("input", "scan", "energy"):
            raise ValueError(rule)
        net = PathModel("token_swiglu", width, features=3)
        net.cell = _TimedCell(Cell(width, rule=rule))
    elif kind in ("swiglu", "gru", "cfc", "liquid", "affine"):
        net = PathModel("token_" + kind, width, features=3)
    else:
        net = Conditional(kind, rule)
    return Forecast((Retrieve if soft else Projected)(net))
