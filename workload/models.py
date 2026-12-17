"""The final feedforward layer integrates work using the current port context."""

import torch
from torch import nn

from harness.storage import require
from longhold import attend
from retime import TimedGRU
from src.models import CfC, Transformer
from study.models import Relaxation, sublayer
from .clock import GENERIC, Generic, Response
from .data import PORTS


def blank(x):
    return torch.zeros_like(x[:, :PORTS, :1])


def attention_bias(x, slopes, full):
    pos = torch.arange(x.size(1), device=x.device)
    diff = pos[None, :] - pos[:, None]
    forbidden = diff > 0 if full else diff != 0
    bias = (slopes * diff).masked_fill(forbidden, -torch.inf)
    bias[:, :, :PORTS] = 0
    return bias


class Branch(nn.Module):
    def __init__(self, width, rule, d, steps, physical):
        super().__init__()
        self.memory = (
            Generic(width, d, rule)
            if rule in GENERIC
            else Response(width, d, rule, steps)
        )
        if not physical:
            self.down = nn.Linear(d, width, bias=False)

    def forward(self, z, x, head):
        h = self.memory(z, x[..., -3:-2], x[..., -1:])
        eps = x[..., -2:-1]
        if not hasattr(self, "down"):
            return h.mean(-1, keepdim=True) + eps
        sign = (head.weight @ self.down.weight).sign()
        return self.down(h + eps * sign)


class Graft(Transformer):
    def __init__(self, task, width, *, rule, d=1, steps=1, physical=False):
        super().__init__(task.name, "swiglu", width)
        self.last.sub = Branch(width, rule, d, steps, physical)
        if physical:
            self.head = nn.Identity()
        else:
            self.head = nn.Linear(width, 1)
            with torch.no_grad():
                w = self.head.weight
                self.last.sub.down.weight.copy_(w.T / (w.square().sum() * d))

    def context(self, x):
        # An event retrieves the rate setting without seeing direction, time or another event.
        tokens = torch.cat((x[..., :-3], torch.zeros_like(x[..., -3:])), dim=-1)
        bias = attention_bias(x, self.slopes, False)
        z = self.first(self.embed(tokens), x[..., -1:], bias)
        return attend(self.last, z, bias)[:, PORTS:]

    def forward(self, x):
        if x.size(1) <= PORTS:
            return blank(x)
        z = self.context(x)
        value = self.last.sub(self.last.sub_norm(z), x[:, PORTS:], self.head)
        out = value if isinstance(self.head, nn.Identity) else self.head(z + value)
        return torch.cat((blank(x), out), 1)


class Direct(nn.Module):
    """Compare exact table lookup with a flattened table or no calibration."""

    def __init__(self, task, width, *, rule, mode="key"):
        super().__init__()
        require(mode in ("key", "flat", "none"), "Unknown conditioning")
        self.mode = mode
        self.encoder = nn.Sequential(
            nn.Linear({"key": 1, "flat": 2 * PORTS, "none": PORTS}[mode], 3 * width),
            nn.SiLU(),
            nn.Linear(3 * width, width),
            nn.SiLU(),
        )
        self.branch = Branch(width, rule, 1, 1, True)

    def forward(self, x):
        if x.size(1) <= PORTS:
            return blank(x)
        prefix, v = x[:, :PORTS], x[:, PORTS:]
        a = v[..., :PORTS]
        if self.mode != "none":
            table = (prefix[..., :PORTS] * prefix[..., PORTS : PORTS + 1]).sum(
                1, keepdim=True
            )
            a = (
                (a * table).sum(-1, keepdim=True)
                if self.mode == "key"
                else torch.cat((a, table.expand_as(a)), -1)
            )
        y = self.branch(self.encoder(a), v, None)
        return torch.cat((blank(x), y), 1)


class Baseline(Transformer):
    """Full event history and time are visible to both attention blocks."""

    def __init__(self, task, width, *, rule):
        super().__init__(
            task.name, rule if rule in ("swiglu", "gru", "cfc") else "swiglu", width
        )
        self.head = nn.Linear(width, 1)
        if rule == "power":
            self.last.sub = TimedGRU(nn.GRU(width, width, batch_first=True), 1, "power")
        elif rule in ("affine", "liquid", "lstm", "delta"):
            self.last.sub = sublayer(rule, width)
        else:
            require(rule in ("swiglu", "gru", "cfc"), "Unknown buffer control")

    def forward(self, x):
        if x.size(1) <= PORTS:
            return blank(x)
        dt = x[..., -1:] / 0.225
        tokens = torch.cat((x[..., :-2], torch.zeros_like(dt), torch.log1p(dt)), -1)
        bias = attention_bias(x, self.slopes, True)
        z = self.first(self.embed(tokens), dt, bias)
        # The unordered calibration has no event dynamics in any arm.
        z = attend(self.last, z, bias)[:, PORTS:]
        u = self.last.sub_norm(z)
        cell = self.last.sub
        if isinstance(cell, nn.ModuleList):
            value = cell[1](cell[0](u)[0])
        elif isinstance(cell, nn.GRU):
            value = cell(u)[0]
        elif isinstance(cell, (CfC, Relaxation)):
            value = cell(u, dt[:, PORTS:])
        else:
            value = cell(u)
        return torch.cat((blank(x), self.head(z + value)), 1)
