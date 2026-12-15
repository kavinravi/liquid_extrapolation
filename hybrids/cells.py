"""Feedforward replacements for the frozen causal Transformer."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from dynamics.clock import Paired
from harness import build_model


def scan(raw, dt, carry=True):
    rate, target = raw.chunk(2, -1)
    gain = -torch.expm1(-F.softplus(rate) * dt)
    drive = gain * target.tanh()
    if not carry:
        return drive
    h = torch.zeros_like(drive[:, 0])
    history = []
    for a, b in zip((1 - gain).unbind(1), drive.unbind(1), strict=True):
        h = a * h + b
        history.append(h)
    return torch.stack(history, 1)


class TwoStage(nn.Module):
    """Two affine scans. Condition the second transition on the first state and the token."""

    def __init__(self, width, *, clock, carry=True, constant=False):
        super().__init__()
        self.context = nn.Linear(width, 2 * width)
        self.response = nn.Linear(2 * width, 2 * width)
        self.clock, self.carry, self.constant = clock, carry, constant

    def forward(self, x, dt):
        t = torch.ones_like(dt) if self.constant else dt / self.clock
        summary = scan(self.context(x), t, self.carry)
        return scan(self.response(torch.cat((x, summary), -1)), t)


class Stack(nn.Module):
    """Match the two stages and direct second-stage token access with two smaller GRUs."""

    def __init__(self, width):
        super().__init__()
        hidden = max(1, round(width * (math.sqrt(265) - 7) / 18))
        self.context = nn.GRU(width, hidden, batch_first=True)
        self.response = nn.GRU(width + hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, width)

    def forward(self, x, dt):
        summary = self.context(x)[0]
        return self.head(self.response(torch.cat((x, summary), -1))[0])


class LowRank(nn.Module):
    def __init__(self, width, *, clock):
        super().__init__()
        self.clock = clock
        rank = max(1, width // 8)
        inner = round((6 * width**2 - width * rank) / (3 * width + rank))
        self.compress = nn.Linear(width, rank, bias=False)
        self.map = nn.Sequential(
            nn.Linear(width + rank, inner), nn.SiLU(), nn.Linear(inner, 2 * width)
        )

    def forward(self, x, dt):
        h = torch.zeros_like(x[:, 0])
        history = []
        for token, t in zip(x.unbind(1), (dt / self.clock).unbind(1), strict=True):
            rate, target = self.map(torch.cat((token, self.compress(h)), -1)).chunk(2, -1)
            h = h - torch.expm1(-F.softplus(rate) * t) * (target.tanh() - h)
            history.append(h)
        return torch.stack(history, 1)


class Depth(nn.Module):
    """Two tied steps within each token. No inter-token memory in this sublayer."""

    def __init__(self, width, *, gated=True):
        super().__init__()
        self.gated = gated
        hidden = (2 if gated else 3) * width
        self.map = nn.Sequential(
            nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, (2 if gated else 1) * width)
        )

    def forward(self, x, dt):
        h = x
        for _ in range(2):
            if self.gated:
                rate, target = self.map(h).chunk(2, -1)
                gain = -torch.expm1(-0.5 * F.softplus(rate))
            else:
                gain, target = 0.5, self.map(h)
            h = h + gain * (target.tanh() - h)
        return h - x


def hybrid(task, width, *, kind, placement="last", position="alibi", **kwargs):
    kinds = {c.__name__: c for c in (TwoStage, Stack, LowRank, Depth, Paired)}
    cls = kinds[kind]
    if cls in (TwoStage, LowRank, Paired):
        kwargs["clock"] = task.dt_scale
    return build_model(
        task,
        dict(
            cell=f"{cls.__module__}:{kind}", placement=placement, position=position, kwargs=kwargs
        ),
        width,
    )
