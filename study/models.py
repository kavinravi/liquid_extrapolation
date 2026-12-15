"""Parameter-matched recurrent alternatives in the pilot Transformer."""

import torch
from torch import nn
from torch.nn import functional as F

from src.models import CfC, SwiGLU, Transformer

CLOCK = {"register": 1.0, "pendulum": 0.1, "switching": 0.25}
ARMS = ("swiglu", "gru", "cfc", "lstm", "fixed", "affine", "liquid", "delta", "cfc_const")
FEEDBACK = ("split_none", "split_rate", "split_value", "split_both")


class SplitCoefficients(nn.Module):
    """Factorial feedback control with the same numbers of active weights in all four cells."""

    def __init__(self, d, arm):
        super().__init__()
        self.rate = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.value = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.feedback_rate = arm in ("split_rate", "split_both")
        self.feedback_value = arm in ("split_value", "split_both")

    def forward(self, combined):
        token, _ = combined.chunk(2, -1)
        local = torch.cat((token, F.silu(token)), -1)
        rate = self.rate(combined if self.feedback_rate else local)
        value = self.value(combined if self.feedback_value else local)
        return torch.cat((rate, value), -1)


class Relaxation(nn.Module):
    """Exponential relaxation. Only 'liquid' feeds its previous state to the rate and target."""

    def __init__(self, d, mode):
        super().__init__()
        self.mode = mode
        if mode == "fixed":
            self.rate = nn.Parameter(torch.zeros(d))
            self.map = nn.Sequential(nn.Linear(d, 3 * d), nn.SiLU(), nn.Linear(3 * d, d))
        elif mode == "affine":
            self.map = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, 2 * d))
        elif mode == "liquid":
            self.map = nn.Sequential(
                nn.Linear(2 * d, 3 * d // 2), nn.SiLU(), nn.Linear(3 * d // 2, 2 * d)
            )
        elif mode in FEEDBACK:
            self.mode = "liquid"
            self.map = SplitCoefficients(d, mode)
        else:
            raise ValueError(mode)

    def forward(self, x, interval):
        if self.mode == "fixed":
            x = torch.stack((self.rate.expand_as(x), self.map(x)), dim=2)
        elif self.mode == "affine":
            x = self.map(x).unflatten(-1, (2, -1))
        h = x.new_zeros((len(x), x.size(-1)))
        history = []
        for token, dt in zip(x.unbind(1), interval.unbind(1), strict=True):
            if self.mode == "liquid":
                rate, value = self.map(torch.cat((token, h), -1)).chunk(2, -1)
            else:
                rate, value = token.unbind(1)
            mix = -torch.expm1(-F.softplus(rate) * dt)
            h = h + mix * (value.tanh() - h)
            history.append(h)
        return torch.stack(history, dim=1)


class GatedDelta(nn.Module):
    """Four addressable matrix memories. Serial gated delta rule, no local convolution."""

    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d)
        self.rates = nn.Linear(d, 8)
        self.gate = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d), nn.Sigmoid())
        self.out = nn.Linear(d, d)

    def forward(self, x):
        q, k, v = self.qkv(x).unflatten(-1, (3, 4, -1)).unbind(2)
        q, k = (F.normalize(t, dim=-1) for t in (q, k))
        decay, write = self.rates(x).sigmoid().unflatten(-1, (2, 4, 1, 1)).unbind(2)
        state = x.new_zeros(len(x), 4, k.size(-1), v.size(-1))
        history = []
        for t in range(x.size(1)):
            key = k[:, t].unsqueeze(-1)
            state = state * decay[:, t]
            error = v[:, t].unsqueeze(-2) - key.transpose(-1, -2) @ state
            state = state + write[:, t] * key * error
            history.append((q[:, t].unsqueeze(-2) @ state).flatten(1))
        return self.out(self.gate(x) * torch.stack(history, 1))


def sublayer(arm, d):
    if arm == "swiglu":
        return SwiGLU(d)
    if arm in ("cfc", "cfc_const"):
        return CfC(d)
    if arm == "gru":
        return nn.GRU(d, d, batch_first=True)
    if arm == "lstm":
        size = 3 * d // 4
        return nn.ModuleList([nn.LSTM(d, size, batch_first=True), nn.Linear(size, d)])
    if arm == "delta":
        return GatedDelta(d)
    if arm in ("affine_const", "liquid_const"):
        return Relaxation(d, arm.removesuffix("_const"))
    return Relaxation(d, arm)


class Hybrid(Transformer):
    """Use the pilot trunk with configurable placement, ALiBi or no position bias."""

    def __init__(self, task, arm, width, placement="last", position="alibi"):
        if placement not in ("first", "last", "both") or position not in ("alibi", "none"):
            raise ValueError((placement, position))
        if arm not in (*ARMS, *FEEDBACK, "affine_const", "liquid_const"):
            raise ValueError(arm)
        native = arm in ("gru", "cfc", "cfc_const") and placement == "last"
        super().__init__(
            task, "cfc" if native and arm == "cfc_const" else arm if native else "swiglu", width
        )
        self.arm = arm
        self.clock = CLOCK[task]
        if position == "none":
            self.slopes.zero_()
        if not native and arm != "swiglu":
            for name in ("first", "last"):
                if placement in (name, "both"):
                    getattr(self, name).sub = sublayer(arm, width)

    def forward(self, x):
        dt = x[..., -1:]
        pos = torch.arange(x.size(1), device=x.device, dtype=x.dtype)
        offsets = pos[None, :] - pos[:, None]
        bias = (self.slopes * offsets).masked_fill(offsets > 0, -torch.inf)
        z = self.embed(x)
        for block in (self.first, self.last):
            batch, length, d = z.shape
            qkv = block.qkv(block.attn_norm(z)).view(batch, length, 3, 4, d // 4)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            z = z + block.out(attn.transpose(1, 2).reshape_as(z))
            u, cell = block.sub_norm(z), block.sub
            if isinstance(cell, CfC):
                change = cell(u, torch.full_like(dt, self.clock) if self.arm == "cfc_const" else dt)
            elif isinstance(cell, nn.GRU):
                change = cell(u)[0]
            elif isinstance(cell, nn.ModuleList):
                change = cell[1](cell[0](u)[0])
            elif isinstance(cell, Relaxation):
                interval = torch.ones_like(dt) if self.arm.endswith("_const") else dt / self.clock
                change = cell(u, interval)
            else:
                change = cell(u)
            z = z + change
        out = self.head(z)
        return x[..., : out.size(-1)] + dt * out if self.regression else out
