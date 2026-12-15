"""Matched pointwise updates and local attention on the same action sequences."""

import torch
from torch import nn
from torch.nn import functional as F

from extension.composition import SIZES, datasets as datasets, summarize as summarize
from extension.flow import STEP, PathModel
from src.models import CfC


class Update(nn.Module):
    """Ablate the interpolation, the two candidates, and the identity carry."""

    def __init__(self, d, kind):
        super().__init__()
        self.kind = kind
        if kind == "elman":
            self.drive = nn.Sequential(
                nn.Linear(d, 5 * d // 2), nn.SiLU(), nn.Linear(5 * d // 2, d)
            )
            self.recur = nn.Linear(d, d, bias=False)
        else:
            heads = {"direct": 1, "average": 2, "multiply": 2, "carry": 2, "gate": 3}[kind]
            mid = round(6 * d / (2 + heads))
            self.map = nn.Sequential(nn.Linear(2 * d, mid), nn.SiLU(), nn.Linear(mid, d * heads))

    def forward(self, x):
        h = torch.zeros_like(x[:, 0])
        history = []
        if self.kind == "elman":
            x = self.drive(x)
        for z in x.unbind(1):
            if self.kind == "elman":
                h = (z + self.recur(h)).tanh()
            else:
                values = self.map(torch.cat((z, h), -1)).split(h.shape[1], -1)
                a = values[0].tanh()
                if self.kind == "direct":
                    h = a
                elif self.kind == "average":
                    h = (a + values[1].tanh()) * 0.5
                elif self.kind == "multiply":
                    h = a * values[1].sigmoid()
                elif self.kind == "carry":
                    h = h + values[1].sigmoid() * (a - h)
                else:
                    h = a + values[2].sigmoid() * (values[1].tanh() - a)
            history.append(h)
        return torch.stack(history, 1)


class ProjectedLSTM(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.memory = nn.LSTM(d, 3 * d // 4, batch_first=True)
        self.proj = nn.Linear(3 * d // 4, d)

    def forward(self, x):
        return self.proj(self.memory(x)[0])


class Window(PathModel):
    """Keep both attention blocks, allowing a fixed number of keys per query."""

    def __init__(self, n, d, kind, span):
        super().__init__("token_" + ("swiglu" if kind == "direct" else kind), d, n + 4, n)
        self.span = span
        if kind == "direct":
            self.kind = kind
            self.cell = Update(d, kind)

    def encode(self, x):
        dt = x[..., -1:]
        pos = torch.arange(x.shape[1], device=x.device)
        offset = pos[None, :] - pos[:, None]
        bias = (self.slopes * offset).masked_fill((offset > 0) | (offset <= -self.span), -torch.inf)
        z = self.embed(torch.cat((x[..., :-1], dt / STEP), -1))
        z = self.first(z, dt, bias)
        b, t, d = z.shape
        q, k, v = (
            self.qkv(self.attn_norm(z)).view(b, t, 3, 4, d // 4).permute(2, 0, 3, 1, 4).unbind(0)
        )
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return z + self.proj(att.transpose(1, 2).reshape(b, t, d))

    def forward(self, x):
        z = self.encode(x)
        u = self.norm(z)
        if isinstance(self.cell, CfC):
            h = self.cell(u, x[..., -1:])
        elif isinstance(self.cell, nn.GRU):
            h = self.cell(u)[0]
        else:
            h = self.cell(u)
        return self.head(z + h)


def model(arm, cfg):
    n, d = SIZES[cfg["task"]], cfg["width"]
    view, kind = arm.split("_")
    if view in ("win2", "win4"):
        return Window(n, d, kind, int(view[-1]))
    if kind in ("cfc", "gru", "liquid"):
        return PathModel(arm, d, n + 4, n)
    if view not in ("point", "token"):
        raise ValueError(view)
    net = PathModel(view + "_cfc", d, n + 4, n)
    net.cell = ProjectedLSTM(d) if kind == "lstm" else Update(d, kind)
    net.kind = kind
    return net
