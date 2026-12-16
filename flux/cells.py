"""Time integration after a moving interval constraint in the last Transformer block."""

import torch
from torch import nn
from torch.nn import functional as F

from harness.storage import require
from retime import TimedGRU
from src.models import CfC
from study.models import Hybrid
from .data import META, PAST

CHANNELS = 10


def project(lower, upper):
    p = torch.zeros_like(lower[:, 0])
    path = []
    for a, b in zip(lower.unbind(1), upper.unbind(1), strict=True):
        p = torch.clamp(p, min=a, max=b)
        path.append(p)
    return torch.stack(path, 1)


def moving_fraction(p, lower, upper):
    """Fraction of a linear boundary segment after it catches the play state."""
    jump = p.diff(dim=1)
    travel = torch.where(jump > 0, lower.diff(dim=1), -upper.diff(dim=1))
    return jump.abs() / torch.where(jump != 0, travel, torch.ones_like(travel))


def ramp(a):
    """Integral weight 1-(1-exp(-a))/a, including zero."""
    small = a < 0.01
    safe = torch.where(small, torch.ones_like(a), a)
    return torch.where(
        small,
        a * (0.5 + a * (-1 / 6 + a * (1 / 24 - a / 120))),
        1 + torch.expm1(-safe) / safe,
    )


def response(p, exposure, fraction=None):
    """Relax toward the moving state, or hold its right endpoint throughout."""
    gain = -torch.expm1(-exposure)
    move = gain if fraction is None else ramp(exposure * fraction)
    drive = gain * p[:, :-1] + move * p.diff(dim=1)
    z = p[:, 0]
    states = [z]
    for g, b in zip(gain.unbind(1), drive.unbind(1), strict=True):
        z = z + (b - g * z)
        states.append(z)
    return torch.stack(states, 1)


class Play(CfC):
    """Identical projections for contact, lag, ramp and feedback ablations."""

    def __init__(self, width, kind):
        nn.Module.__init__(self)
        self.kind = kind
        if kind == "play":
            self.bounds = nn.Sequential(
                nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, 2 * width)
            )
        else:
            self.bounds = nn.Sequential(
                nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2 * width)
            )
            self.rate = nn.Sequential(
                nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width)
            )

    def forward(self, x, dt):
        a, b = self.bounds(x).chunk(2, -1)
        center = a.tanh()
        radius = b.sigmoid() * 0.5
        lower, upper = center - radius, center + radius
        if self.kind == "linear":
            # The second branch changes the point target without opening a strip.
            p = (center + b.tanh()) * 0.5
        else:
            p = project(lower, upper)
        if self.kind == "play":
            return p
        token = x[:, 1:]
        context = p[:, :-1] if self.kind == "feedback" else F.silu(token)
        exposure = F.softplus(self.rate(torch.cat((token, context), -1))) * dt[:, 1:]
        if self.kind == "hold":
            return response(p, exposure)
        fraction = 1 if self.kind == "linear" else moving_fraction(p, lower, upper)
        return response(p, exposure, fraction)


class Content(nn.Module):
    """Only the transition receives the extra clock channel."""

    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def forward(self, x):
        return self.linear(x[..., :-1])


def features(x, blind=False):
    past = x[:, 0, :META]
    b, h = past.chunk(2, -1)
    step, temp, slope, known, d, interval = x[..., META:].unbind(-1)

    def extend(v):
        return torch.cat((v[:, :1].expand(-1, PAST + 1), v), 1)

    full = torch.cat((b, known), 1)
    dt = torch.cat((step[:, :1].expand_as(b), d), 1)
    clock = torch.cat((step[:, :1].expand_as(b), interval), 1)
    db = full.diff(dim=1, prepend=full[:, :1])
    dy = torch.cat((h - h[:, -1:], torch.zeros_like(known)), 1)
    observed = torch.cat((torch.ones_like(h), torch.zeros_like(known)), 1)
    relative = full - b[:, -1:]
    tokens = torch.stack(
        (
            full / 0.1,
            relative / 0.02,
            db / 0.004,
            db / dt / 0.001,
            h[:, -1:].expand_as(full),
            torch.zeros_like(dy) if blind else 4 * dy,
            observed,
            extend(temp),
            torch.log(dt / 4),
            db.abs() / 0.004,
        ),
        -1,
    )
    return tokens, clock / 4, slope * relative[:, PAST + 1 :]


SPECIAL = ("play", "hold", "ramp", "feedback", "linear")


class Forecast(nn.Module):
    def __init__(self, task, width, *, arm, clock="time", blind=False, anchor=True):
        super().__init__()
        require(
            clock in ("time", "path", "unit")
            and isinstance(blind, bool)
            and isinstance(anchor, bool),
            "Unknown readout",
        )
        self.arm, self.clock, self.blind, self.anchor = arm, clock, blind, anchor
        if arm == "standalone":
            h = round(2.5 * width)
            self.net = nn.GRU(CHANNELS, h, batch_first=True)
            self.head = nn.Linear(h, 1)
        elif arm == "mlp":
            h = round(4.34 * width)
            self.net = nn.Sequential(
                nn.Linear(CHANNELS, h),
                nn.SiLU(),
                nn.Linear(h, h),
                nn.SiLU(),
                nn.Linear(h, 1),
            )
        else:
            native = "swiglu" if arm in SPECIAL else "gru" if arm == "timed" else arm
            self.net = Hybrid(task.name, native, width)
            self.net.regression = False
            self.net.embed = Content(self.net.embed)
            if arm in SPECIAL:
                self.net.last.sub = Play(width, arm)
            elif arm == "timed":
                self.net.last.sub = TimedGRU(self.net.last.sub, 1.0, "power")

    def forward(self, x):
        tokens, time, base = features(x, self.blind)
        if self.arm == "mlp":
            y = self.net(tokens)
        elif self.arm == "standalone":
            y = self.head(self.net(tokens)[0])
        else:
            if self.clock == "path":
                time = tokens[..., 2].abs() * 2
            elif self.clock == "unit":
                time = torch.ones_like(time)
            y = self.net(torch.cat((tokens, time[..., None]), -1))
        y = y[:, PAST + 1 :]
        return y + base[..., None] if self.anchor else y
