"""Read a bounded recurrent state in the final Transformer feedforward sublayer."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from harness.storage import require
from retime import TimedGRU
from src.models import CfC, Transformer
from stiction.cells import advance
from study.models import sublayer


RULES = (
    "adaptive",
    "free",
    "viscous",
    "frozen",
    "input",
    "affine",
    "positive",
    "instant",
    "timeblind",
)


def change(h, c, r, nu, eta, t, rule):
    """c-r <= 1, c+r >= 0. All states stay in [0,1] before the readout probe."""
    if rule in ("adaptive", "timeblind", "frozen"):
        y = advance(h, c, nu / r, -nu, t, rule)
        return y.clamp(0, 1) if rule == "frozen" else y
    if rule in ("positive", "affine", "input"):
        target = c.clamp(0, 1)
        if rule == "positive":
            return advance(h, target, nu / r, -nu, t, rule)
        rate = (
            nu * (0.5 + r) if rule == "affine" else nu / r * F.relu((c - 0.5).abs() - r)
        )
        return h - torch.expm1(-t * rate) * (target - h)
    delta = c - h
    excess = F.relu(delta - r) - F.relu(-delta - r)
    if rule == "instant":
        return torch.where(t > 0, h + excess, h)
    gain = -torch.expm1(-nu * t)
    if rule == "free":
        v = eta * excess.abs()
        gain = gain * (1 + v) / (1 + gain * v)
    return h + gain * excess


class Memory(nn.Module):
    def __init__(self, d, rule):
        super().__init__()
        require(rule in RULES and d in (1, 4, 8, 16), "Unknown peak memory")
        self.rule = rule
        self.direction = nn.Linear(2, d, bias=False)
        self.coefficients = nn.Linear(3, 2 * d)
        if rule == "free":
            self.curvature = nn.Linear(3, d)
        with torch.no_grad():
            theta = torch.arange(d) * 2 * math.pi / d
            self.direction.weight.copy_(torch.stack([theta.cos(), theta.sin()], 1))
            self.coefficients.bias.zero_()

    def forward(self, x):
        drive = x[..., :3]
        u, v = self.coefficients(drive).chunk(2, -1)
        radius = 0.08 + 0.84 * u.sigmoid()
        nu = 0.2 + 1.5 * F.softplus(v)
        c = (0.5 + self.direction(drive[..., :2])).clamp(-radius, 1 + radius)
        eta = F.softplus(self.curvature(drive)) if self.rule == "free" else u
        h = torch.zeros_like(c[:, 0])
        states = []
        for args in zip(
            *(z.unbind(1) for z in (c, radius, nu, eta, x[..., 4:5])), strict=True
        ):
            h = change(h, *args, self.rule)
            states.append(h)
        return torch.stack(states, 1)


class Coupled(nn.Module):
    """Use the same number of normalized state coordinates for the full feedback controls."""

    def __init__(self, d, rule):
        super().__init__()
        self.steps = 4 if rule.endswith("4") else 1
        rule = rule.removesuffix("4")
        self.lift = nn.Linear(3, d)
        self.core = (
            TimedGRU(nn.GRU(d, d, batch_first=True), 1, "power")
            if rule == "power"
            else sublayer(rule, d)
        )

    def forward(self, x):
        v, t = self.lift(x[..., :3]), x[..., 4:5]
        n = self.steps
        if n > 1:
            v, t = v.repeat_interleave(n, 1), t.repeat_interleave(n, 1) / n
        value = self.core(v, t)[:, n - 1 :: n]
        return 0.5 + 0.5 * value


class Threshold(nn.Module):
    """Learn the sensor direction and a bank of scalar threshold writers."""

    def __init__(self, d):
        super().__init__()
        self.direction = nn.Parameter(torch.tensor([1.0, 0.0]))
        self.level = nn.Parameter(torch.logit(torch.arange(1, d + 1) / (d + 1)))
        self.speed = nn.Linear(3, d)

    def forward(self, x):
        drive = x[..., :3]
        delta = (drive[..., :2] @ self.direction)[..., None] - self.level.sigmoid()
        rate = (F.relu(delta) + F.relu(-1 - delta)) * 8 * F.softplus(self.speed(drive))
        gain = -torch.expm1(-x[..., 4:5] * rate)
        target = (delta > 0).to(x.dtype)
        h = torch.zeros_like(gain[:, 0])
        states = []
        for a, v in zip(gain.unbind(1), target.unbind(1), strict=True):
            h = h + a * (v - h)
            states.append(h)
        return torch.stack(states, 1)


class Branch(CfC):
    """A positive contextual gate leaves the sign of each readout weight known."""

    def __init__(self, width, d, rule):
        nn.Module.__init__(self)
        self.gate = nn.Linear(width, d)
        self.down = nn.Linear(d, width, bias=False)
        if rule in ("power", "power4", "liquid", "liquid4"):
            self.memory = Coupled(d, rule)
        elif rule == "threshold":
            self.memory = Threshold(d)
        else:
            self.memory = Memory(d, rule)

    def forward(self, x, packet):
        z = self.memory(packet)
        return self.down((z + packet[..., 5:]) * (0.2 + 1.6 * self.gate(x).sigmoid()))


class Direct(nn.Module):
    """The same state equations without attention or a residual stream."""

    def __init__(self, task, width, *, cell, d):
        super().__init__()
        self.memory = Memory(d, cell)
        self.read = nn.Linear(d, 1)

    def forward(self, x):
        return self.read(self.memory(x) + x[..., 3:4] * self.read.weight.sign())


class Timed(CfC):
    def __init__(self, width, rule):
        nn.Module.__init__(self)
        self.cell = sublayer(rule, width)

    def forward(self, x, dt):
        if isinstance(self.cell, nn.ModuleList):
            return self.cell[1](self.cell[0](x)[0])
        return self.cell(x, dt)


class Graft(Transformer):
    def __init__(self, task, width, *, cell, d=0, global_context=False):
        super().__init__(task.name, "swiglu", width)
        self.head = nn.Linear(width, 1)
        self.full = global_context
        if d:
            self.last.sub = Branch(width, d, cell)
        elif cell == "power":
            self.last.sub = TimedGRU(nn.GRU(width, width, batch_first=True), 1, "power")
        elif cell in ("liquid", "affine", "lstm"):
            self.last.sub = Timed(width, cell)
        elif cell != "swiglu":
            self.last.sub = sublayer(cell, width)

    def forward(self, x):
        dt = x[..., 4:5]
        pos = torch.arange(x.size(1), device=x.device)
        offset = pos[None, :] - pos[:, None]
        forbidden = offset > 0
        if not self.full:
            forbidden = forbidden | (offset < -2)
        bias = (self.slopes * offset).masked_fill(forbidden, -torch.inf)
        tokens = torch.cat((x[..., :3], -torch.expm1(-dt)), dim=2)
        z = self.first(self.embed(tokens), dt, bias)
        packet = dt
        if isinstance(self.last.sub, Branch):
            # x[...,3] is zero except at the final query of a readout sensitivity test.
            sign = (self.head.weight @ self.last.sub.down.weight).sign()
            packet = torch.cat((x, x[..., 3:4] * sign), -1)
        return self.head(self.last(z, packet, bias))
