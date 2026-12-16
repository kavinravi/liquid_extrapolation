"""Control model. Infer fixed parameters once, then follow the physical B path."""

import torch
from torch import nn
from torch.nn import functional as F

from harness.storage import require
from study.models import Hybrid
from .cells import CHANNELS, features, ramp
from .data import META, PAST


def integrate(delta, dt, state, memory, free, bound, *, hold=False):
    """Clip a ramp at the first wall, integrating one lag before and after contact."""
    positions = [state]
    for move in delta.unbind(1):
        state = (state + move).clamp(-1, 1)
        positions.append(state)
    q = torch.stack(positions, 1)
    change = q.diff(dim=1)
    speed = delta.abs()
    # An exactly stationary input stays in the free regime.
    gap = 1 - delta.sign() * q[:, :-1]
    hit = speed > gap
    safe = torch.where(hit, speed, torch.ones_like(speed))
    fraction = torch.where(hit, gap / safe, torch.ones_like(speed))
    a = free[:, None] * dt * fraction
    b = bound[:, None] * dt * (1 - fraction)
    gain = -torch.expm1(-a - b)
    weight = gain if hold else -torch.expm1(-b) + torch.exp(-b) * ramp(a)
    drive = gain * q[:, :-1] + weight * change
    z = memory
    path = []
    for g, c in zip(gain.unbind(1), drive.unbind(1), strict=True):
        z = z + (c - g * z)
        path.append(z)
    return q[:, 1:] - q[:, :1], torch.stack(path, 1) - memory[:, None]


class Calibration(nn.Module):
    """Compare analytic continuation with the unrestricted feedforward grafts."""

    def __init__(self, task, width, *, mode="contact", flat=False, blind=False):
        super().__init__()
        require(mode in ("contact", "tied", "hold", "unit"), "Unknown contact rule")
        self.mode, self.flat, self.blind = mode, flat, blind
        outputs = 4 * width + 1
        if flat:
            self.encoder = nn.Sequential(
                nn.Linear((PAST + 1) * CHANNELS, 3 * width),
                nn.SiLU(),
                nn.Linear(3 * width, outputs),
            )
        else:
            hidden = width - 4
            self.encoder = Hybrid(task.name, "swiglu", hidden)
            self.encoder.regression = False
            self.encoder.head = nn.Sequential(
                nn.LayerNorm(hidden), nn.Linear(hidden, outputs)
            )
        self.register_buffer("radius", torch.logspace(-1.5, 1, width))
        self.readout = nn.Linear(2 * width, 1, bias=False)

    def forward(self, x):
        tokens, time, base = features(x, self.blind)
        past = tokens[:, : PAST + 1]
        if self.flat:
            code = self.encoder(past.flatten(1))
        else:
            code = self.encoder(past)[:, -1]
        state, memory, u, v = code[:, :-1].chunk(4, -1)
        free, bound = F.softplus(u), F.softplus(v)
        if self.mode == "tied":
            free = bound = (free + bound) / 2
        values = x[..., META + 3]
        start = x[:, :1, PAST]
        delta = values.diff(dim=1, prepend=start)[..., None] / (0.02 * self.radius)
        dt = time[:, PAST + 1 :, None]
        if self.mode == "unit":
            dt = torch.ones_like(dt)
        a, b = integrate(
            delta,
            dt,
            state.tanh(),
            memory.tanh(),
            free,
            bound,
            hold=self.mode == "hold",
        )
        linear = base + code[:, -1:] * (values - start) / 0.02
        return linear[..., None] + self.readout(torch.cat((a, b), -1))
