"""Attention and state updates for commands held over variable intervals."""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import contexts
from basisfit import Basis
from cascade.integral import affine, transitions
from extension import paths
from harness import TASKS
from src.tasks import DIMS
from study.models import CLOCK

NAMES = ["held_" + k + "_calibration" for k in contexts.KINDS]


def summary(raw, targets):
    result = {k: contexts.score(raw[k], y) for k, y in targets.items()}
    for k in ("equal", "uneven"):
        change = raw[k][:, 1::2].astype(float) - raw["longer"]
        result[k].update(
            move_rms=float(np.sqrt(np.mean(change**2))),
            move_max=float(np.abs(change).max()),
        )
    return result


@contextmanager
def installed():
    with contexts.installed():
        tasks = {
            name: replace(TASKS["context_" + k], name=name)
            for k, name in zip(contexts.KINDS, NAMES, strict=True)
        }
        with (
            patch.dict(TASKS, tasks, clear=True),
            patch.dict(DIMS, {n: (5, 1) for n in tasks}),
            patch.dict(CLOCK, {n: 0.25 for n in tasks}),
            patch.object(paths, "summarize", summary),
        ):
            yield


def clock_bias(exposure, triangle, *, mass, origin):
    """Exposure is batch x head x time. An optional rest token spans the entire past."""
    # A short triangular product keeps accumulated time deterministic on CUDA.
    time = exposure @ triangle
    bias = time.unsqueeze(-2) - time.unsqueeze(-1)
    if mass:
        held = exposure[..., int(origin) :]
        weight = (-torch.expm1(-held)).clamp_min(torch.finfo(held.dtype).tiny).log()
        if origin:
            weight = torch.cat([torch.zeros_like(exposure[..., :1]), weight], -1)
        bias = bias + weight.unsqueeze(-2)
    return bias.masked_fill(triangle.T == 0, -torch.inf)


def response(params, dt, kind):
    """A coordinatewise flow driven only by the current held command."""
    r, s, v, c = params.chunk(4, -1)
    a, u = F.softplus(r), v.tanh()
    if kind in ("lag", "end"):
        mix = c.sigmoid()
        # The second stage approaches (1-mix) * u + mix * first_state.
        _, gain, drive = transitions(
            a,
            u,
            F.softplus(s),
            2 * (1 - mix) * u,
            2 * mix,
            dt,
            route="target",
            rule="integral" if kind == "lag" else "end",
        )
        return affine(gain, drive)
    k = 0.9 * s.tanh()
    u = u * c.sigmoid()
    if kind == "affine":
        return affine(-torch.expm1(-a * dt * (1 + k * u / 2)), u)
    if kind not in ("warp", "frozen"):
        raise ValueError(kind)
    x = a * dt
    if kind == "warp":
        x = -torch.expm1(-x)
        u = u * (1 + k * u / 2)
    h = torch.zeros_like(u[:, 0])
    states = []
    for bend, gain, target in zip(k.unbind(1), x.unbind(1), u.unbind(1), strict=True):
        if kind == "warp":
            start = h * (1 + bend * h / 2)
            z = start + gain * (target - start)
            h = 2 * z / (1 + (1 + 2 * bend * z).sqrt())
        else:
            scale = (1 + bend * (h + target) / 2) / (1 + bend * h)
            h = h - torch.expm1(-gain * scale) * (target - h)
        states.append(h)
    return torch.stack(states, 1)


class Carry(nn.Module):
    def __init__(self, d, kind):
        super().__init__()
        self.kind = kind
        self.up = nn.Linear(d, 4 * d)
        self.read = nn.Linear(d, d)
        self.down = nn.Linear(d, d, bias=False)

    def forward(self, local, context, dt):
        state = response(self.up(local), dt, self.kind)
        return self.down(F.silu(self.read(context)) * state)


class Interval(Basis):
    def __init__(
        self,
        task,
        width,
        *,
        timing="mass",
        origin=True,
        local=True,
        content="none",
        rates="slow",
        cell="swiglu",
        both=False,
    ):
        super().__init__(task, width, spec="swiglu")
        if timing not in ("index", "time", "mass") or content not in (
            "none",
            "dt",
            "elapsed",
        ):
            raise ValueError((timing, content))
        if cell not in ("swiglu", "warp", "frozen", "affine", "lag", "end"):
            raise ValueError(cell)
        self.timing, self.origin, self.local, self.content = (
            timing,
            origin,
            local,
            content,
        )
        net = self.encoder
        if rates in ("fast", "learned", "command"):
            net.slopes.copy_(torch.tensor([1, 0.5, 0.25, 0.125]).view(4, 1, 1))
        elif rates != "slow":
            raise ValueError(rates)
        if cell != "swiglu":
            net.last.sub = Carry(width, cell)
            if both:
                net.first.sub = Carry(width, cell)
        if rates in ("learned", "command"):
            self.log_rate = nn.Parameter(net.slopes.view(1, 4, 1).expm1().log())
        if rates == "command":
            self.modulate = nn.Linear(2, 4, bias=False)
            nn.init.zeros_(self.modulate.weight)

    def features(self, commands):
        net = self.encoder
        start = int(self.origin)
        tokens = commands.new_zeros(len(commands), commands.size(1) + start, 5)
        tokens[:, start:, :2] = commands[..., :2]
        if self.origin:
            tokens[:, 0, 3] = 1
        triangle = commands.new_ones(tokens.size(1), tokens.size(1)).triu()
        dt = commands[..., 2] / 0.25
        if self.origin:
            dt = torch.cat((torch.zeros_like(dt[:, :1]), dt), dim=-1)
        if self.content == "elapsed":
            tokens[..., 2] = dt @ triangle
        if self.content != "none":
            tokens[..., 4] = dt * 0.25
        rates = net.slopes.view(1, 4, 1)
        if hasattr(self, "log_rate"):
            log_rate = self.log_rate
            if hasattr(self, "modulate"):
                log_rate = log_rate + self.modulate(tokens[..., :2]).transpose(1, 2)
            rates = F.softplus(log_rate)
        exposure = rates * (
            torch.ones_like(dt) if self.timing == "index" else dt
        ).unsqueeze(1)
        bias = clock_bias(
            exposure, triangle, mass=self.timing == "mass", origin=self.origin
        )
        z = raw = net.embed(tokens)
        d = z.size(-1)
        for block in (net.first, net.last):
            if self.local and block is net.last:
                # A repeated command must offer the same key and value in both blocks.
                qkv = block.qkv
                q = F.linear(block.attn_norm(z), qkv.weight[:d], qkv.bias[:d])
                kv = F.linear(block.attn_norm(raw), qkv.weight[d:], qkv.bias[d:])
                vectors = torch.cat([q, kv], -1)
            else:
                vectors = block.qkv(block.attn_norm(z))
            q, k, v = vectors.unflatten(-1, (3, 4, -1)).permute(2, 0, 3, 1, 4).unbind(0)
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            z = z + block.out(attn.transpose(1, 2).reshape_as(z))
            context = block.sub_norm(z)
            if isinstance(block.sub, Carry):
                z = z + block.sub(block.sub_norm(raw), context, dt.unsqueeze(-1))
            else:
                z = z + block.sub(context)
        return self.output(net.head(z[:, start:]))
