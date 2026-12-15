"""Causal Transformer with one interchangeable final sublayer."""

import torch
from torch import nn
from torch.nn import functional as F

from .tasks import DIMS

ARMS = ("swiglu", "gru", "cfc")


class SwiGLU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(2 * width, width)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, -1)
        return self.down(F.silu(gate) * value)


class CfC(nn.Module):
    """Default gated raminmh/CfC CfcCell with one SiLU layer and four stacked heads."""

    def __init__(self, width):
        super().__init__()
        self.backbone = nn.Linear(2 * width, width)
        self.heads = nn.Linear(width, 4 * width)

    def forward(self, x, dt):
        h = x.new_zeros(x.size(0), x.size(2))
        states = []
        for token, delta in zip(x.unbind(1), dt.unbind(1), strict=True):
            z = F.silu(self.backbone(torch.cat((token, h), -1)))
            p, q, a, b = self.heads(z).chunk(4, -1)
            gate = torch.sigmoid(a * delta + b)
            h = (1 - gate) * p.tanh() + gate * q.tanh()
            states.append(h)
        return torch.stack(states, 1)


class Block(nn.Module):
    def __init__(self, width, arm):
        super().__init__()
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.sub_norm = nn.LayerNorm(width)
        if arm == "gru":
            self.sub = nn.GRU(width, width, batch_first=True)
        elif arm == "cfc":
            self.sub = CfC(width)
        elif arm == "swiglu":
            self.sub = SwiGLU(width)
        else:
            raise ValueError(f"Unknown arm {arm!r}")

    def forward(self, x, dt, bias):
        batch, length, width = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(batch, length, 3, 4, width // 4)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(attn.transpose(1, 2).reshape_as(x))
        z = self.sub_norm(x)
        if isinstance(self.sub, CfC):
            return x + self.sub(z, dt)
        if isinstance(self.sub, nn.GRU):
            return x + self.sub(z)[0]
        return x + self.sub(z)


class Transformer(nn.Module):
    def __init__(self, task, arm, width):
        super().__init__()
        if width <= 0 or width % 4:
            raise ValueError("Width must be a positive multiple of four")
        features, outputs = DIMS[task]
        self.regression = task != "register"
        self.embed = nn.Linear(features, width)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, outputs))
        self.register_buffer("slopes", torch.tensor([1 / 4, 1 / 16, 1 / 64, 1 / 256]).view(4, 1, 1))
        # Construct the differing sublayer last so common weights share initialization.
        self.first = Block(width, "swiglu")
        self.last = Block(width, arm)

    def forward(self, x):
        dt = x[..., -1:]
        pos = torch.arange(x.size(1), device=x.device, dtype=x.dtype)
        offsets = pos[None, :] - pos[:, None]
        bias = self.slopes * offsets.masked_fill(offsets > 0, -torch.inf)
        z = self.first(self.embed(x), dt, bias)
        out = self.head(self.last(z, dt, bias))
        if self.regression:
            return x[..., : out.size(-1)] + dt * out
        return out
