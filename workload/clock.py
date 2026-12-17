"""A bounded liquid rate that can change continuously inside each work pulse."""

import torch
from torch import nn
from torch.nn import functional as F

from harness.storage import require
from retime import TimedGRU
from study.models import sublayer

RULES = (
    "flow",
    "variable",
    "soft",
    "smooth",
    "input",
    "frozen",
    "entry",
    "clip",
    "blind",
)
GENERIC = ("affine", "liquid", "power", "gru", "cfc")


def travel(d, w, rho, power, rule, steps=1):
    """Remaining distance to a source or sink, in normalized units."""
    if rule == "clip":
        return F.relu(d - w)
    if rule == "input":
        return d * (-2 * w).exp()
    if rule in ("frozen", "entry"):
        for _ in range(steps):
            tau = d.clamp_min(rho)
            if rule == "entry":
                tau = tau.pow(power)
            d = d * (-w / steps / tau).exp()
        return d
    if rule in ("flow", "blind"):
        left = F.relu(d - rho)
        return F.relu(left - w) + d.clamp_max(rho) * (-F.relu(w - left) / rho).exp()
    b = rho.pow(power)
    if rule == "variable":
        remaining = (torch.maximum(d, rho).pow(power) - b) / power - w
        far = (b + power * F.relu(remaining)).pow(1 / power)
        return torch.minimum(d, far) * (-F.relu(-remaining) / b).exp()
    # Here u=(d/rho)**power. Avoid exp(u) at high rates.
    u = (d.clamp_min(1e-17) / rho).pow(power)
    y = F.softplus(u + (-torch.expm1(-u)).log() - power * w / b, threshold=40)
    return torch.where(d > 0, rho * y.clamp_min(1e-30).pow(1 / power), 0.0)


class Response(nn.Module):
    def __init__(self, width, d, rule, steps=1):
        super().__init__()
        require(rule in RULES and d > 0, "Unknown store response")
        require(
            steps == 1 or (rule in ("frozen", "entry") and steps > 1), "Invalid solver"
        )
        self.d, self.rule, self.steps = d, rule, steps
        self.speed = nn.Linear(width, d)
        if rule in ("variable", "entry", "smooth"):
            self.exponent = nn.Parameter(torch.full((d,), 0.65))
        if rule in ("soft", "smooth"):
            self.edge = nn.Parameter(torch.full((d,), -2.0))

    def coefficients(self, c):
        speed = (2.5 * (self.speed(c) / 2.5).tanh()).exp()
        power = (
            self.exponent.clamp(0.15, 1.4)
            if hasattr(self, "exponent")
            else c.new_ones(self.d)
        )
        rho = (
            0.0005 + 0.08 * self.edge.sigmoid()
            if hasattr(self, "edge")
            else c.new_full((self.d,), 1 / 512)
        )
        return speed, rho, power

    def forward(self, c, x, t):
        speed, rho, power = self.coefficients(c)
        work = speed * (0.225 if self.rule == "blind" else t)
        h = torch.zeros_like(work[:, 0])
        states = []
        for z, w in zip(x.unbind(1), work.unbind(1), strict=True):
            d = torch.where(z > 0, 1 - h, h)
            end = travel(d, w, rho, power, self.rule, self.steps)
            h = torch.where(z > 0, 1 - end, end)
            states.append(h)
        return torch.stack(states, 1)


class Generic(nn.Module):
    """Other memories on the same per-command attention and unit state range."""

    def __init__(self, width, d, rule):
        super().__init__()
        self.d = d
        self.lift = nn.Linear(width + 2, d)
        self.core = (
            TimedGRU(nn.GRU(d, d, batch_first=True), 0.225, "power")
            if rule == "power"
            else sublayer(rule, d)
        )

    def forward(self, c, x, t):
        z = self.lift(torch.cat((c, 2 * x - 1, torch.log1p(t / 0.225)), -1))
        if isinstance(self.core, nn.GRU):
            y = self.core(z)[0]
        elif isinstance(self.core, TimedGRU):
            y = self.core(z, t)
        else:
            y = self.core(z, t / 0.225)
        return 0.5 + 0.5 * y
