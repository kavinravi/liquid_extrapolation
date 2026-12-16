"""Run a frozen two-block Transformer at endpoints of held commands."""

import math

import torch
import torch.nn.functional as F

from basisfit import Basis, combine
from contexts import COUNT, META
from dwell import clock_bias

RULES = (
    "duration",
    "span",
    "mass",
    "first",
    "last",
    "end",
    "partial",
    "pool",
    "exact",
)


def positions(slopes, count, mass=True):
    triangle = count.new_ones(count.size(1), count.size(1)).triu()
    exposure = slopes.reshape(1, -1, 1) * count.unsqueeze(1)
    return clock_bias(exposure, triangle, mass=mass, origin=False)


def states(block, x, bias, first_share, exact):
    """Reconstruct the first copy's attention from the last, reusing one query."""
    q, k, v = (
        block.qkv(block.attn_norm(x))
        .unflatten(-1, (3, 4, -1))
        .permute(2, 0, 3, 1, 4)
        .unbind()
    )
    dots = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
    w = torch.softmax(dots + bias, -1)
    attn = w @ v
    # Fraction of the row mass lost by deleting the second copy.
    lost = w.diagonal(dim1=-2, dim2=-1) * (1 - first_share)
    change = (lost / (1 - lost)).unsqueeze(-1) * (attn - v)
    end = x + block.out(attn.transpose(1, 2).reshape_as(x))
    delta = F.linear(change.transpose(1, 2).reshape_as(x), block.out.weight)
    h = end + block.sub(block.sub_norm(end))
    if exact:
        early = end + delta
        return h, early + block.sub(block.sub_norm(early))
    return h, h + delta


def finish(block, end, early, bias, first_share, exact):
    """Queries use endpoints. Approximate keys and values, or keep them both."""
    d = end.size(-1)
    layer = block.qkv

    a, b = block.attn_norm(early), block.attn_norm(end)
    q = F.linear(b, layer.weight[:d], layer.bias[:d])
    q = q.unflatten(-1, (4, -1)).transpose(1, 2)
    if exact:
        hidden = torch.stack((a, b), 2).flatten(1, 2)
        log_share = torch.stack((first_share, 1 - first_share), -1).log()
        bias = (bias.unsqueeze(-1) + log_share.unsqueeze(-3)).flatten(-2)
    else:
        # Pool normalized states before the expensive key and value projections.
        hidden = (a + b) * 0.5
    kv = F.linear(hidden, layer.weight[d:], layer.bias[d:])
    k, v = kv.unflatten(-1, (2, 4, -1)).permute(2, 0, 3, 1, 4).unbind()
    z = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    x = end + block.out(z.transpose(1, 2).reshape_as(end))
    return x + block.sub(block.sub_norm(x))


class Folded(Basis):
    def __init__(self, task, width, *, method):
        super().__init__(task, width, spec="swiglu")
        if method not in RULES:
            raise ValueError(method)
        self.method = method
        self.requires_grad_(False)

    def query(self, commands):
        net = self.encoder
        mode = self.method
        dt = commands[..., 2]
        count = torch.where(dt > 0.325, 2, 1).to(dt.dtype)
        unit = torch.ones_like(count)
        step = dt if mode in ("span", "mass") else dt / count
        u = commands[..., :2]
        x = net.embed(torch.cat((u, torch.zeros_like(u), step[..., None]), -1))
        if mode == "duration":
            count = unit
        bias = positions(net.slopes, count, mass=mode != "span")
        if mode in ("exact", "partial", "pool"):
            early = torch.where(
                count[:, None] == 2, torch.sigmoid(-net.slopes.view(1, -1, 1)), 1.0
            )
            last, first = states(net.first, x, bias, early, mode != "partial")
            z = finish(net.last, last, first, bias, early, mode == "exact")
        else:
            first = positions(net.slopes, unit) if mode == "last" else bias
            last = positions(net.slopes, unit) if mode == "first" else bias
            z = net.first(x, step[..., None], first)
            z = net.last(z, step[..., None], last)
        return self.output(net.head(z))

    def forward(self, x):
        past = x[:, 0, :META].reshape(len(x), COUNT, 4)
        prefix = self.features(past[..., [0, 1, 3]])
        return combine(prefix, self.query(x[..., META:]), past[..., 2:3], self.rule)
