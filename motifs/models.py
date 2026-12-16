"""Causal sequence models, linear-in-start heads, and shared generators."""

import torch
from torch import nn

from extension.flow import STEP, PathModel

from . import Task

DIRECT = ("swiglu", "gru", "liquid", "affine", "cfc", "delta", "standalone")
HEADS = ("read_swiglu", "read_gru", "read_liquid")
PHYSICAL = ("skew", "one", "full", "fixed", "midpoint")
MODELS = DIRECT + HEADS + PHYSICAL


class Sequence(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.linear = kind in HEADS
        if kind == "standalone":
            self.net = nn.GRU(8, round(2.5 * width), batch_first=True)
            self.head = nn.Linear(self.net.hidden_size, 1)
        else:
            self.net = PathModel(
                "token_" + kind.removeprefix("read_"),
                width,
                features=4 if self.linear else 8,
                outputs=4 if self.linear else 1,
            )

    def forward(self, x):
        inputs = torch.cat((x[..., 4:7] if self.linear else x[..., :7], x[..., -1:] * STEP), -1)
        y = self.head(self.net(inputs)[0]) if isinstance(self.net, nn.GRU) else self.net(inputs)
        if self.linear:
            y = (y * x[:, :1, :4]).sum(-1, keepdim=True)
        return y * x[..., 7:8]


class Shared(nn.Module):
    """Unobserved sensor and unrestricted rotation planes in the four reset coordinates."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.read = nn.Parameter(0.04 * torch.randn(4))
        self.rot = nn.Parameter(0.02 * torch.randn(3, 6))
        self.register_buffer("lower", torch.tril_indices(4, 4, offset=-1))
        if kind != "skew":
            self.dissipation = nn.Parameter(0.04 * torch.randn(3, 4 if kind == "one" else 10))
            if kind != "one":
                self.register_buffer("triangle", torch.tril_indices(4, 4))

    def rates(self):
        a = self.rot.new_zeros((3, 4, 4))
        a[:, self.lower[0], self.lower[1]] = 3 * self.rot
        a = a - a.mT
        if self.kind != "skew":
            if self.kind == "one":
                b = 3 * self.dissipation[..., None]
            else:
                b = torch.zeros_like(a)
                b[:, self.triangle[0], self.triangle[1]] = 3 * self.dissipation
            a = a - b @ b.mT
        return a

    def forward(self, x):
        g = self.rates()[x[..., 4:7].argmax(-1)]
        t = x[..., -1, None, None]
        z = g * (0.825 if self.kind == "fixed" else t)
        if self.kind == "midpoint":
            eye = torch.eye(4, dtype=x.dtype, device=x.device)
            steps = torch.linalg.solve(eye - z / 2, eye + z / 2)
        else:
            steps = torch.linalg.matrix_exp(z)
        row = x[:, :1, :4]
        states = []
        for step in steps.unbind(1):
            row = row @ step
            states.append(row)
        return (torch.cat(states, dim=1) @ (3 * self.read[:, None])) * x[..., 7:8]


def model(task, width, kind):
    if not isinstance(task, Task) or kind not in MODELS:
        raise ValueError(kind)
    return Shared(kind) if kind in PHYSICAL else Sequence(width, kind)
