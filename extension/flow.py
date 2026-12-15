"""Hybrid mechanisms that isolate how elapsed time enters a transition."""

import torch
from torch import nn
from torch.nn import functional as F

from src.models import Block, CfC, SwiGLU
from study.models import Relaxation, sublayer

STEP = 0.24
EXACT = ("cubic", "pitchfork", "spiral", "affine")


def cubic_step(h, center, a, b, dt):
    """Exact solution of e'=a e-b e^3 for e=h-center, with stable a=0 limit."""
    z = 2 * a * dt
    small = z.abs() < 1e-3
    ratio = torch.where(small, 1 + z / 2 + z.square() / 6, z.expm1() / torch.where(small, 1.0, z))
    e = h - center
    return center + e * (z / 2).exp() * torch.rsqrt(1 + 2 * b * e.square() * dt * ratio)


def spiral_step(h, center, rate, omega, dt):
    """Exact decay and rotation of each coordinate pair toward its input-conditioned center."""
    x, y = (h - center).chunk(2, -1)
    theta = omega * dt
    c, s = theta.cos(), theta.sin()
    gain = (-rate * dt).exp()
    return center + torch.cat((gain * (x * c - y * s), gain * (x * s + y * c)), -1)


class Flow(nn.Module):
    def __init__(self, d, kind):
        super().__init__()
        if kind not in ("cubic", "pitchfork", "spiral"):
            raise ValueError(kind)
        self.kind = kind
        hidden, outputs = (2 * d, 2 * d) if kind == "spiral" else (3 * d // 2, 3 * d)
        self.coef = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, outputs))

    def forward(self, x, dt):
        d = x.size(-1)
        c, raw, extra = self.coef(x).split(
            (d, d // 2, d // 2) if self.kind == "spiral" else (d, d, d), -1
        )
        if self.kind == "spiral":
            a = F.softplus(raw)
            b = 2 * extra.tanh()
            step = spiral_step
        else:
            # Shifted tanh allows two attracting equilibria only in the pitchfork arm.
            a = -F.softplus(raw) if self.kind == "cubic" else 1.25 * raw.tanh() - 0.5
            b = F.softplus(extra)
            step = cubic_step
        h = torch.zeros_like(x[:, 0])
        history = []
        for values in zip(*(v.unbind(1) for v in (c.tanh(), a, b, dt)), strict=True):
            h = step(h, *values)
            history.append(h)
        return torch.stack(history, 1)


def event_bias(controls, slopes):
    """Attend once per changed control. A split never gives a past event another vote."""
    change = (controls[:, 1:] != controls[:, :-1]).any(-1)
    starts = F.pad(change, (1, 0), value=True)
    event = starts.long().cumsum(1)
    offset = event[:, None, :] - event[:, :, None]
    blocked = (offset > 0) | ~starts[:, None, :]
    return (slopes * offset[:, None]).masked_fill(blocked[:, None], -torch.inf)


class PathModel(nn.Module):
    """Predict the control response from zero. No observations or future controls are provided."""

    def __init__(self, arm, d, features=3, outputs=1):
        super().__init__()
        if d <= 0 or d % 4:
            raise ValueError(d)
        self.view, self.kind = arm.split("_", 1)
        if self.view not in ("token", "event", "point"):
            raise ValueError(arm)
        self.embed = nn.Linear(features if self.view == "token" else features - 1, d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, outputs))
        self.register_buffer(
            "slopes", torch.tensor([0.25, 0.0625, 0.015625, 0.00390625]).view(4, 1, 1)
        )
        self.norm = nn.LayerNorm(d)
        if self.view == "point":
            middle = round(14 * d / 4)
            self.first = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, middle),
                nn.SiLU(),
                nn.Linear(middle, d),
                nn.SiLU(),
                nn.Linear(d, middle),
                nn.SiLU(),
                nn.Linear(middle, d),
            )
        else:
            self.first = Block(d, "swiglu")
            self.attn_norm = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.proj = nn.Linear(d, d)
        if self.kind in ("spiral", "cubic", "pitchfork"):
            self.cell = Flow(d, self.kind)
        else:
            self.cell = sublayer(self.kind, d)
        if self.view != "token" and self.kind == "gru":
            self.time_vector = nn.Parameter(torch.randn(d) * 0.1)
        if isinstance(self.cell, SwiGLU) and self.view != "token":
            raise ValueError("A static event-only MLP has no access to time")

    def forward(self, x):
        dt = x[..., -1:]
        control = x[..., :-1]
        delta = dt / STEP
        if self.view == "token":
            z = self.embed(torch.cat((control, delta), -1))
            pos = torch.arange(x.size(1), device=x.device)
            offset = pos[None, :] - pos[:, None]
            bias = (self.slopes * offset).masked_fill(offset > 0, -torch.inf)
        else:
            z = self.embed(control)
            if self.view == "event":
                bias = event_bias(control, self.slopes)
        if self.view == "point":
            z = z + self.first(z)
        else:
            z = self.first(z, dt, bias)
            b, t, d = z.shape
            q, k, v = (
                self.qkv(self.attn_norm(z))
                .view(b, t, 3, 4, d // 4)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            z = z + self.proj(a.transpose(1, 2).reshape(b, t, d))
        u = self.norm(z)
        if isinstance(self.cell, (Flow, Relaxation)):
            state = self.cell(u, delta)
        elif isinstance(self.cell, CfC):
            state = self.cell(u, dt)
        elif isinstance(self.cell, nn.GRU):
            state = self.cell(u if self.view == "token" else u + delta * self.time_vector)[0]
        else:
            state = self.cell(u)
        return self.head(z + state)
