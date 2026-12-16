"""Vary the input duration, attention span and recurrent interval independently."""

import torch
from torch import nn
from torch.nn import functional as F

from basisfit import Basis
from folding import Folded, positions
from harness.storage import require
from hybrids.cells import scan
from retime import TimedGRU
from retrofits import clock
from study.models import Relaxation

STAGES = ("mean", "decay", "first", "last", "local")
SOURCES = ("gru", "power", "affine", "liquid", "two_stage_both", "standalone_liquid")


def treatments():
    for m in SOURCES:
        yield m, "duration"
        if m != "standalone_liquid":
            yield m, "mass"
            yield m, "end"
        if m != "gru":
            yield m, "short"
    yield "gru", "power"
    for method in STAGES:
        yield "two_stage_both", method


def ratio(x, n):
    """Sum exp(-k*x) over k=0..n-1 including the limit as x goes to zero."""
    denom = -torch.expm1(-x)
    return torch.where(
        x == 0, n, -torch.expm1(-n * x) / denom.clamp_min(torch.finfo(x.dtype).tiny)
    )


def weights(x, y, n):
    """Each output rate y weights each input decay x over n held copies."""
    x = x.unsqueeze(-2)
    y = y.unsqueeze(-1)
    n = n.unsqueeze(-1)
    scale = torch.exp(-x - (n - 1) * torch.minimum(x, y))
    return scale * ratio((x - y).abs(), n) / ratio(y, n)


def local(cell, u, dt, n, x, target, residual):
    """Reference with separate nonlinear response evaluations at all eight candidate times."""
    require((n <= 8).all(), "Reference supports at most eight copies")
    k = torch.arange(1, 9, device=u.device, dtype=u.dtype)[:, None]
    valid = k <= n.unsqueeze(-2)
    states = (
        target.unsqueeze(-2) + residual.unsqueeze(-2) * (-k * x.unsqueeze(-2)).exp()
    )
    token = u.unsqueeze(-2).expand_as(states)
    rates, values = cell.response(torch.cat((token, states), -1)).chunk(2, -1)
    decay = F.softplus(rates) * dt.unsqueeze(-2) * valid
    later = decay.transpose(-1, -2) @ torch.tril(u.new_ones(8, 8), -1)
    drive = (
        -torch.expm1(-decay) * values.tanh() * (-later.transpose(-1, -2)).exp()
    ).sum(-2)
    h = torch.zeros_like(u[:, 0])
    out = []
    for a, b in zip((-decay.sum(-2)).exp().unbind(1), drive.unbind(1), strict=True):
        h = a * h + b
        out.append(h)
    return torch.stack(out, 1)


def staged(cell, u, dt, n, method):
    """Integrate the first scan once, then estimate its influence on the second."""
    interval = dt / cell.clock
    raw = cell.context(u)
    summary = scan(raw, interval)
    previous = F.pad(summary[:, :-1], (0, 0, 1, 0))
    rate, value = raw.chunk(2, -1)
    x = F.softplus(rate) * interval / n
    target = value.tanh()
    residual = previous - target
    if method == "local":
        return local(cell, u, interval / n, n, x, target, residual)
    mean = target + residual * (-x).exp() * ratio(x, n) / n
    avg = torch.where(n == 1, summary, mean)
    raw = cell.response(torch.cat((u, avg), -1))
    if method == "decay":
        rate, value = raw.chunk(2, -1)
        y = F.softplus(rate) * interval / n
        matrix = cell.response.weight[u.size(-1) :, u.size(-1) :]
        correction = ((weights(x, y, n) * matrix) @ residual.unsqueeze(-1)).squeeze(-1)
        logits = value + F.linear(target - mean, matrix) + correction
        raw = torch.cat((rate, torch.where(n == 1, value, logits)), -1)
    return scan(raw, interval)


def attend(block, z, bias):
    q, k, v = (
        block.qkv(block.attn_norm(z))
        .unflatten(-1, (3, 4, -1))
        .permute(2, 0, 3, 1, 4)
        .unbind()
    )
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    return z + block.out(out.transpose(1, 2).reshape_as(z))


class Reclock(Basis):
    """Apply only on the query. Calibration always runs the original encoder."""

    forward = Folded.forward

    def __init__(self, task, width, *, spec, source, method):
        require((source, method) in treatments(), "Unknown clock treatment")
        super().__init__(task, width, spec=spec)
        self.method = method
        self.requires_grad_(False)

    def query(self, commands):
        net = self.encoder
        method = self.method
        dt = commands[..., -1:]
        n = clock(dt, "end")
        step = dt if method == "mass" else dt / n
        interval = step if method == "short" else dt
        u = commands[..., :2]
        if self.plain:
            z = self.lift(torch.cat((u, step), -1))
            return self.output(net(z, interval / 0.25))
        count = torch.ones_like(n) if method == "duration" else n
        bias = positions(net.slopes, count.squeeze(-1))
        z = net.embed(torch.cat((u, torch.zeros_like(u), step), -1))
        for name in ("first", "last"):
            block = getattr(net, name)
            sub = block.sub
            if isinstance(sub, Relaxation):
                z = attend(block, z, bias)
                z = z + sub(block.sub_norm(z), interval / net.clock)
            elif method == "power" and isinstance(sub, nn.GRU):
                z = attend(block, z, bias)
                z = z + TimedGRU(sub, 1.0, "power")(block.sub_norm(z), n)
            elif method in ("mean", "decay", "local", name):
                z = attend(block, z, bias)
                mode = "decay" if method == name else method
                z = z + staged(sub.cell, block.sub_norm(z), dt, n, mode)
            else:
                z = block(z, interval, bias)
        return self.output(net.head(z))
