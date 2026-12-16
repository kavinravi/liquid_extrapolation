"""Follow a piecewise-linear B trajectory with an interval-aware Transformer."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from basisfit import combine
from dwell import Carry, clock_bias
from flux.cells import features
from flux.data import META, PAST
from harness.storage import require
from study.models import Hybrid


def flow(move, leak, bend, frozen=False):
    """Solve dq/dt = r (m-q) (1+a q)/(1+a m) on constant-velocity segments."""
    exposure = move.abs() + leak
    m = move / torch.where(exposure > 0, exposure, torch.ones_like(exposure))
    k = m * bend
    g = -torch.expm1(-exposure)
    q = torch.zeros_like(m[:, 0])
    out = []
    if frozen:
        for target, a, d in zip(
            m.unbind(1), k.unbind(1), exposure.unbind(1), strict=True
        ):
            q = q - torch.expm1(-d * (1 + a * q) / (1 + a * target)) * (target - q)
            out.append(q)
    else:
        # A fractional-linear map per channel, homogeneous under segment subdivision.
        c = k * g
        b = 1 + k * m * (1 - g)
        numerator = m * g
        multiplier = 1 - g + k * m
        for u, v, w, z in zip(
            numerator.unbind(1),
            multiplier.unbind(1),
            b.unbind(1),
            c.unbind(1),
            strict=True,
        ):
            q = (u + v * q) / (w + z * q)
            out.append(q)
    return torch.stack(out, 1)


class Field(Carry):
    def __init__(self, width, kind):
        super().__init__(width, kind)
        self.register_buffer(
            "radius", torch.logspace(math.log10(0.0005), math.log10(0.16), width)
        )

    def forward(self, local, context, dt, db):
        speed, rate, amplitude, value = self.up(local).chunk(4, -1)
        move = (db / self.radius) * speed.tanh().exp()
        leak = (dt / 8) * rate.tanh().exp()
        if self.kind == "static":
            leak = torch.zeros_like(leak)
            move = move * (0.5 + rate.sigmoid())
        bend = {"opposed": -0.85, "linear": 0.0}.get(self.kind, 0.85)
        q = flow(move, leak, bend, self.kind == "frozen")
        weight = amplitude.sigmoid() * value.sigmoid()
        return self.down(F.silu(self.read(context)) * weight * q)


SPECIAL = ("positive", "opposed", "linear", "static", "frozen")
GENERIC = ("warp", "lag", "affine")


def tokens(x, blind):
    """Exclude variable knots from keys and state parameters. Keep B for endpoint queries."""
    source, time, base = features(x, blind)
    b = source[..., 0]
    start = b[:, PAST : PAST + 1]
    hist = source[..., 6]
    speed = source[..., 3]
    local = torch.stack(
        (
            start.expand_as(b),
            source[..., 4],
            source[..., 5],
            hist,
            source[..., 7],
            speed,
            speed.abs(),
            speed * speed.abs(),
            hist * (b - start),
            speed.tanh(),
        ),
        -1,
    )
    potential = torch.stack((b - start, b**2 - start**2, b**3 - start**3), -1)
    db = b.diff(dim=1, prepend=b[:, :1]) * 0.1
    return local, potential, db[..., None], time, base


class Forecast(nn.Module):
    def __init__(
        self,
        task,
        width,
        *,
        cell,
        rule="direct",
        attention="mass",
        both=False,
        blind=False,
    ):
        super().__init__()
        require(
            cell in ("swiglu", *SPECIAL, *GENERIC)
            and rule in ("direct", "ridge")
            and attention in ("mass", "index", "context")
            and isinstance(both, bool)
            and isinstance(blind, bool)
            and not (blind and rule == "ridge"),
            "Unknown field model",
        )
        self.attention, self.rule, self.blind = attention, rule, blind
        net = self.net = Hybrid(task.name, "swiglu", width)
        net.head[-1] = nn.Linear(width, 1, bias=False)
        net.slopes.copy_(torch.tensor([1.0, 0.25, 0.0625, 0.015625]).view(4, 1, 1))
        self.potential = nn.Linear(3, width, bias=False)
        if cell != "swiglu":
            for block in (net.first, net.last) if both else (net.last,):
                block.sub = (
                    Field(width, cell) if cell in SPECIAL else Carry(width, cell)
                )

    def forward(self, x):
        net = self.net
        raw, potential, db, dt, base = tokens(x, self.blind)
        local = net.embed(raw)
        z = local + self.potential(potential)
        triangle = z.new_ones(z.size(1), z.size(1)).triu()
        mass = self.attention != "index"
        exposure = net.slopes.view(1, 4, 1) * (
            dt if mass else torch.ones_like(dt)
        ).unsqueeze(1)
        bias = clock_bias(exposure, triangle, mass=mass, origin=True)
        for block in (net.first, net.last):
            qkv = block.qkv
            d = z.size(-1)
            q = F.linear(block.attn_norm(z), qkv.weight[:d], qkv.bias[:d])
            source = z if self.attention == "context" else local
            kv = F.linear(block.attn_norm(source), qkv.weight[d:], qkv.bias[d:])
            q, k, v = (
                torch.cat((q, kv), -1)
                .unflatten(-1, (3, 4, -1))
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            result = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            z = z + block.out(result.transpose(1, 2).reshape_as(z))
            u = block.sub_norm(z)
            if isinstance(block.sub, Field):
                change = block.sub(block.sub_norm(local), u, dt[..., None], db)
            elif isinstance(block.sub, Carry):
                change = block.sub(block.sub_norm(local), u, dt[..., None])
            else:
                change = block.sub(u)
            z = z + change
        values = net.head[0](z)
        phi = values - values[:, PAST : PAST + 1]
        pred = net.head[1](phi)
        future = pred[:, PAST + 1 :] + base[..., None]
        if self.rule == "ridge":
            b, h = x[:, 0, :META].chunk(2, -1)
            residual = (
                h[:, :-1]
                - h[:, -1:]
                - x[:, 0, META + 2 : META + 3] * (b[:, :-1] - b[:, -1:])
            )
            error = residual[..., None] - pred[:, :PAST]
            future = future + combine(phi[:, :PAST], phi[:, PAST + 1 :], error, "ridge")
        return future
