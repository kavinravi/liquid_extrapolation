"""A continuous update whose learned inverse time constant can reach zero."""

import torch
from torch.nn import functional as F

from cascade.integral import mean_decay
from dwell import Carry
from harness.storage import require

RULES = (
    "adaptive",
    "frozen",
    "positive",
    "input",
    "timeblind",
    "viscous",
    "instant",
    "quadratic",
)


def advance(h, c, a, b, t, rule):
    """Exact flow for dh/dt = ReLU(a |c-h| + b) (c-h), and matched controls."""
    delta = c - h
    if rule in ("viscous", "instant", "quadratic"):
        radius = 0.65 * torch.sigmoid(b - 0.5)
        excess = F.relu(delta - radius) - F.relu(-delta - radius)
        if rule == "instant":
            return torch.where(t > 0, h + excess, h)
        if rule == "viscous":
            return h - torch.expm1(-a * t) * excess
        # d^2 approaches radius^2 only when d exceeds the radius.
        d = delta.abs().maximum(radius)
        new = (
            radius.square() + torch.exp(-2 * a * t) * (d.square() - radius.square())
        ).sqrt()
        return h - torch.expm1(-2 * a * t) * excess * (d + radius) / (d + new)
    if rule == "input":
        return h - torch.expm1(-F.relu(a * c.abs() + b) * t) * delta
    if rule == "positive":
        b = b.abs() + 0.01
    if rule == "timeblind":
        t = (t > 0).to(t.dtype)
    motion = a * delta.abs()
    rate = F.relu(motion + b)
    if rule == "frozen":
        return h - torch.expm1(-rate * t) * delta
    # Writing the gain this way also covers b=0 and never exponentiates a positive number.
    area = t * mean_decay(torch.where(b >= 0, b, -b) * t)
    gain = rate * area / (1 + torch.where(b >= 0, motion, rate) * area)
    return h + gain * delta


class Rate(Carry):
    """Same four projections as the other interval branches, with a state-dependent rate."""

    def __init__(self, width, rule, steps=1):
        require(rule in RULES, "Unknown liquid update")
        super().__init__(width, rule)
        self.steps = steps

    def forward(self, local, context, dt):
        u, v, w, g = self.up(local).chunk(4, -1)
        c = v.tanh()
        a = 0.1 + 2 * F.softplus(u)
        b = w.tanh()
        state = carry(c, a, b, dt, self.kind, self.steps)
        return self.down(F.silu(self.read(context)) * g.sigmoid() * state)


def carry(center, slope, bias, dt, rule, steps=1):
    h = torch.zeros_like(center[:, 0])
    if steps > 1:
        dt = dt / steps
    trace = []
    for c, a, b, t in zip(
        center.unbind(1), slope.unbind(1), bias.unbind(1), dt.unbind(1), strict=True
    ):
        for _ in range(steps):
            h = advance(h, c, a, b, t, rule)
        trace.append(h)
    return torch.stack(trace, 1)
