"""Exact traversal of a positive piecewise constant voltage-dependent clock."""

import torch
from torch import nn
from torch.nn import functional as F
from harness.storage import require


def portions(x):
    return x - F.pad(x[..., 1:], (0, 1))


def elapsed(s, levels, c):
    return (portions(F.relu(s - levels)) * c).sum(-1, keepdim=True)


def advance(h, x, t, c, b, tc):
    # T(s) is linear on each log-distance bin. Allocate t along its time axis.
    s = -(x - h).abs().clamp_min(1e-30).log()
    start = elapsed(s, b, c)
    time = portions(torch.minimum(F.relu(start + t - tc), t))
    distance = (time / c).sum(-1, keepdim=True)
    return h - torch.expm1(-distance) * (x - h)


class Clock(nn.Module):
    def __init__(self, bins, rule, steps=1):
        super().__init__()
        require(
            rule in ("flow", "frozen", "smooth", "blind", "input", "mean", "parallel"),
            "Unknown charge rule",
        )
        require(
            bins >= 1 and steps >= 1 and (steps == 1 or rule in ("frozen", "smooth")),
            "Invalid discretization",
        )
        self.rule = rule
        self.steps = steps
        self.register_buffer(
            "positions", (torch.arange(bins, dtype=torch.float64) + 0.5) / bins
        )
        self.register_buffer(
            "knots", -(1 - torch.arange(bins, dtype=torch.float64) / bins).log()
        )
        self.register_buffer("prefix", torch.ones(bins, bins).triu(1))

    def forward(self, voltage, source, t, c):
        rule = self.rule
        n = c.shape[-1]
        if rule == "blind":
            t = (t > 0).to(t.dtype) * 0.095
        if rule in ("flow", "blind"):
            b = self.knots.to(t)
            widths = F.pad(torch.diff(b), (0, 1))
            ordered = torch.where(source > 0, c, c.flip(-1))
            tc = (ordered * widths) @ self.prefix.to(t)
        out = []
        h = voltage
        for j, (x, dt) in enumerate(zip(source.unbind(1), t.unbind(1), strict=True)):
            table = c[:, j]
            if rule in ("flow", "blind"):
                h = advance(h, x, dt, ordered[:, j], b, tc[:, j])
            elif rule == "parallel":
                h = h - torch.expm1(-dt / table) * (x - h)
            elif rule in ("input", "mean"):
                rate = (
                    table.mean(-1, keepdim=True)
                    if rule == "mean"
                    else torch.where(x > 0, table[:, :1], table[:, -1:])
                )
                h = h - torch.expm1(-dt / rate) * (x - h)
            else:
                for _ in range(self.steps):
                    if rule == "smooth":
                        weight = F.relu(
                            1
                            - (
                                h.clamp(0.5 / n, 1 - 0.5 / n) - self.positions.to(t)
                            ).abs()
                            * n
                        )
                    else:
                        i = (h * n).floor().clamp(0, n - 1)
                        weight = (i == torch.arange(n, device=h.device)).to(t.dtype)
                    value = (weight * table).sum(-1, keepdim=True)
                    h = h - torch.expm1(-dt / (self.steps * value)) * (x - h)
            out.append(h)
        return torch.stack(out, 1)
