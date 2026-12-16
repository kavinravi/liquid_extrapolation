"""Attention over held commands with a delayed impulse response."""

import torch
from torch import nn
from torch.nn import functional as F

from dwell import Carry, Interval


def delay_bias(exposure, triangle, order, logits=None):
    """Log mass of each causal interval, with the remaining tail on the rest token."""
    times = exposure @ triangle
    age = (times.unsqueeze(-1) - times.unsqueeze(-2)).clamp_min(0)
    held = exposure[..., 1:]

    def cdf(k):
        p = (
            -torch.expm1(-held)
            if k == 1
            else torch.special.gammainc(torch.full_like(held, k), held)
        )
        return torch.cat((torch.ones_like(exposure[..., :1]), p), -1).unsqueeze(-2)

    first = cdf(1)
    second = cdf(2)
    mass = second + age * first
    if order != 2:
        third = cdf(3) + age * (second + 0.5 * age * first)
        if order == 3:
            mass = third
        elif order == "mix" and logits is not None:
            a, b, c = logits.softmax(-1).unbind(-1)
            mass = a * first + b * mass + c * third
        else:
            raise ValueError(order)
    bias = mass.clamp_min(torch.finfo(mass.dtype).tiny).log() - age
    return bias.masked_fill(triangle.T == 0, -torch.inf)


class Delayed(Interval):
    def __init__(self, task, width, *, order, local, lag):
        super().__init__(
            task,
            width,
            rates="command",
            local=local,
            cell="lag" if lag else "swiglu",
            both=lag,
        )
        if order not in (2, 3, "mix"):
            raise ValueError(order)
        self.order = order
        self.logits = (
            nn.Parameter(torch.zeros(1, 4, 1, 1, 3)) if order == "mix" else None
        )

    def features(self, commands):
        net = self.encoder
        tokens = commands.new_zeros(len(commands), commands.size(1) + 1, 5)
        tokens[:, 1:, :2] = commands[..., :2]
        tokens[:, 0, 3] = 1
        triangle = commands.new_ones(tokens.size(1), tokens.size(1)).triu()
        dt = F.pad(commands[..., 2] / 0.25, (1, 0))
        rates = F.softplus(
            self.log_rate + self.modulate(tokens[..., :2]).transpose(1, 2)
        )
        bias = delay_bias(rates * dt.unsqueeze(1), triangle, self.order, self.logits)
        # Keep the frozen Interval projections identical, including the local KV ablation.
        z = raw = net.embed(tokens)
        d = z.size(-1)
        for block in (net.first, net.last):
            if self.local and block is net.last:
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
        return self.output(net.head(z[:, 1:]))
