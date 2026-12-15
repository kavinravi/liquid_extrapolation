"""Hybrid cells that preserve rest under switching and odd symmetry under drive reversal."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from extension.flow import STEP
from extension.structured import StateReadout


class Context(nn.Module):
    def forward(self, x, dt):
        return x


def radial(q, v, attenuation, cosine, sine, metric, drag):
    """Exact held rotation in (sqrt(s) q, v/sqrt(s)), before the input kick."""
    if drag is not None:
        energy = metric * q.square() + v.square() / metric
        attenuation = attenuation * torch.rsqrt(1 + drag * energy)
    return attenuation * (cosine * q + sine * v / metric), attenuation * (
        cosine * v - sine * metric * q
    )


class Driven(nn.Module):
    def __init__(self, task, width, *, kind, local=False, conditioning="power"):
        super().__init__()
        if width % 4 or task.family != "paths":
            raise ValueError("Expected command paths and width divisible by four")
        self.encoder = StateReadout(("local" if local else "linear") + "_spiral", width)
        self.head = self.encoder.head
        self.encoder.head = nn.Identity()
        self.encoder.cell = Context()
        self.kind = kind
        if conditioning not in ("power", "mode", "raw"):
            raise ValueError("Unknown conditioning")
        self.conditioning = conditioning
        if kind == "gru":
            self.drive = nn.Linear(width, 3 * width)
            self.state = nn.Linear(width, 3 * width, bias=False)
        elif kind == "liquid":
            hidden = round(1.25 * width)
            self.state = nn.Linear(width, width, bias=False)
            self.drive = nn.Sequential(
                nn.Linear(2 * width, hidden), nn.SiLU(), nn.Linear(hidden, 2 * width)
            )
        else:
            size = dict(linear=5, radial=6, common=5, free=6, damped=8)[kind] * width // 2
            hidden = round(6 * width * width / (width + size))
            self.drive = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, size))

    def forward(self, x):
        u, dt = x[..., :1], x[..., -1:] / STEP
        if self.conditioning != "raw":
            magnitude = u.square() if self.conditioning == "power" else torch.zeros_like(u)
            x = torch.cat((magnitude, x[..., 1:]), -1)
        else:
            u = torch.ones_like(u)
        c = self.encoder(x)
        if self.kind in ("gru", "liquid"):
            history = self.gated(c, u, dt)
        else:
            h = self.drive(c)
            impulse, params = h.split((c.shape[-1], h.shape[-1] - c.shape[-1]), -1)
            kick = impulse.tanh() * u
            history = self.pairs(params, kick, dt)
        return self.head(torch.stack(history, dim=1))

    def gated(self, context, u, dt):
        gru = self.kind == "gru"
        if gru:
            context = self.drive(context)
        h = u.new_zeros(len(u), self.head.in_features)
        rows = []
        for x, pulse, t in zip(context.unbind(1), u.unbind(1), dt.unbind(1), strict=True):
            if gru:
                r, z, drive = x.chunk(3, -1)
                a, b, w = self.state(h).chunk(3, -1)
                prop = pulse * drive + (r + a.square()).sigmoid() * w
                step = (-z - b.square()).sigmoid()
            else:
                rate, drive = self.drive(torch.cat((x, h.square()), -1)).chunk(2, -1)
                prop = pulse * drive + self.state(h)
                step = -torch.expm1(-t * F.softplus(rate))
            h = h + step * (prop.tanh() - h)
            rows.append(h)
        return rows

    def pairs(self, params, impulse, dt):
        q = v = torch.zeros_like(impulse[:, 0, : impulse.size(-1) // 2])
        free = self.kind in ("free", "damped")
        if free:
            a, b, c, d, *extra = params.split(q.shape[-1], -1)
            if extra:
                wx, wy = (F.softplus(z) for z in extra)
        else:
            r, frequency, *extra = params.split(q.shape[-1], -1)
            alpha = F.softplus(r - 1) + 0.01
            decay = (-alpha * dt).exp()
            angle = math.pi * frequency.sigmoid() * dt
            co, si = angle.cos(), angle.sin()
            metric = (
                torch.ones_like(alpha)
                if self.kind == "common"
                else (1.5 * extra.pop(0).tanh()).exp()
            )
            if extra:
                weight = -F.softplus(extra[0]) * torch.expm1(-2 * alpha * dt) / alpha
        rows = []
        for i in range(impulse.size(1)):
            if free:
                if extra:
                    scale = torch.rsqrt(1 + wx[:, i] * q.square() + wy[:, i] * v.square())
                    q, v = q * scale, v * scale
                q, v = a[:, i] * q + b[:, i] * v, c[:, i] * q + d[:, i] * v
            else:
                q, v = radial(
                    q,
                    v,
                    decay[:, i],
                    co[:, i],
                    si[:, i],
                    metric[:, i],
                    weight[:, i] if extra else None,
                )
            u, w = impulse[:, i].chunk(2, -1)
            q, v = q + u, v + w
            rows.append(torch.cat((q, v), -1))
        return rows
