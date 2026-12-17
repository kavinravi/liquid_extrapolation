"""Predict a device-specific clock in place of the final Transformer feedforward layer."""

import torch
from torch import nn

from harness.storage import require
from longhold import attend
from retime import TimedGRU
from src.models import Transformer
from study.models import Relaxation, sublayer
from .clock import Clock
from .data import PROBES


def logs(probes):
    return probes[..., 3].clamp_min(0.001).log()


def prior(probes, grid):
    mid = (probes[..., 1] + probes[..., 2]) * 0.5
    weight = -0.5 * ((mid.unsqueeze(1) - grid[:, None]) / 0.063) ** 2
    return (weight.softmax(-1) * logs(probes).unsqueeze(1)).sum(-1)


def read(table, v, motion):
    return motion(
        v[:, 0, 1:2], v[..., :1], v[..., 5:6], table.expand(-1, v.shape[1], -1)
    )


def tokens(x):
    context, program = x[:, :PROBES], x[:, PROBES:]
    probe = torch.cat(
        [
            context[..., :3],
            logs(context).unsqueeze(-1),
            context[..., 4:5],
            context[..., 5:] * 40,
        ],
        -1,
    )
    cmd = torch.cat([program[..., :5], torch.log1p(10 * program[..., 5:])], -1)
    return torch.cat([probe, cmd], 1)


def blank(x):
    return torch.zeros_like(x[:, :PROBES, :1])


class Response(nn.Module):
    def __init__(self, width, rule, bins, steps, physical, anchor):
        super().__init__()
        self.motion = Clock(bins, rule, steps)
        self.table = nn.Linear(width, bins)
        self.anchor = anchor
        self.physical = physical
        if not physical:
            self.down = nn.Linear(bins if rule == "parallel" else 1, width, bias=False)

    def forward(self, context, x):
        log = 3 * (self.table(context) / 3).tanh()
        if self.anchor:
            log = log + prior(x[:, :PROBES], self.motion.positions.to(x)).unsqueeze(1)
        return read(log.exp(), x[:, PROBES:], self.motion)


class Graft(Transformer):
    """Attention reads the calibration once. A scalar state passes between commands."""

    def __init__(
        self,
        task,
        width,
        *,
        rule,
        bins=16,
        steps=1,
        physical=False,
        anchor=False,
        raw=False,
    ):
        super().__init__(task.name, "swiglu", width)
        require(not raw or not anchor, "A prior needs derived observations")
        self.raw = raw
        self.last.sub = Response(width, rule, bins, steps, physical, anchor)
        if physical:
            self.head = nn.Identity()
        else:
            self.head = nn.Linear(width, 1)
            with torch.no_grad():
                w = self.head.weight
                # Start at unit gain on the scalar state, or the mean of parallel channels.
                self.last.sub.down.weight.copy_(
                    w.T / (w.square().sum() * self.last.sub.down.in_features)
                )

    def forward(self, x):
        if x.shape[1] <= PROBES:
            return blank(x)
        # A single read token summarizes the unordered calibration, before any commands.
        v = tokens(x[:, :PROBES])
        if self.raw:
            v[..., 3] = 0
        a = torch.cat((v, torch.zeros_like(v[:, :1])), 1)
        z = self.first(self.embed(a), a[..., -1:], None)
        z = attend(self.last, z, None)[:, -1:]
        branch = self.last.sub
        h = branch(self.last.sub_norm(z), x)
        if branch.physical:
            y = h.mean(-1, keepdim=True)
        else:
            y = self.head(z + branch.down(h))
        return torch.cat((blank(x), y), 1)


class Flat(nn.Module):
    """A sorted calibration table supplied to a dense network without attention."""

    def __init__(self, task, width, *, rule="flow", bins=16, anchor=False):
        super().__init__()
        self.motion = Clock(bins, rule)
        self.anchor = anchor
        self.net = nn.Sequential(
            nn.Linear(PROBES * 6, 3 * width),
            nn.SiLU(),
            nn.Linear(3 * width, 3 * width),
            nn.SiLU(),
            nn.Linear(3 * width, bins),
        )

    def forward(self, x):
        if x.shape[1] <= PROBES:
            return blank(x)
        v = tokens(x[:, :PROBES])
        order = v[..., 1].argsort(dim=1)
        v = v.gather(1, order.unsqueeze(-1).expand_as(v))
        a = 3 * (self.net(v.flatten(1)) / 3).tanh()
        if self.anchor:
            a = a + prior(x[:, :PROBES], self.motion.positions.to(x))
        h = read(a.exp().unsqueeze(1), x[:, PROBES:], self.motion)
        return torch.cat((blank(x), h), 1)


class Baseline(Transformer):
    """Full-context causal comparison. All arms see the same measured inputs and times."""

    def __init__(self, task, width, *, rule):
        native = rule in ("gru", "swiglu", "cfc")
        super().__init__(task.name, rule if native else "swiglu", width)
        self.head = nn.Linear(width, 1)
        if not native:
            require(
                rule in ("lstm", "power", "liquid", "affine"),
                "Unsupported charge control",
            )
            if rule == "power":
                self.last.sub = TimedGRU(
                    nn.GRU(width, width, batch_first=True), 0.1, "power"
                )
            else:
                self.last.sub = sublayer(rule, width)

    def forward(self, x):
        if x.size(1) <= PROBES:
            return blank(x)
        v = tokens(x)
        pos = torch.arange(x.size(1), device=x.device)
        delta = pos[None, :] - pos[:, None]
        # Same bidirectional calibration. Query tokens cannot see the next program step.
        mask = delta > 0
        mask[:PROBES, :PROBES] = False
        bias = (self.slopes * delta).masked_fill(mask, -torch.inf)
        bias[:, :, :PROBES] = 0.0
        dt = x[..., 5:]
        z = self.first(self.embed(v), dt, bias)
        cell = self.last.sub
        if isinstance(cell, (nn.ModuleList, Relaxation)):
            z = attend(self.last, z, bias)
            u = self.last.sub_norm(z)
            out = (
                cell[1](cell[0](u)[0])
                if isinstance(cell, nn.ModuleList)
                else cell(u, dt / 0.1)
            )
            z = z + out
        else:
            z = self.last(z, dt, bias)
        y = self.head(z)
        return torch.cat((blank(x), y[:, PROBES:]), 1)
