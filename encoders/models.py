"""Share the same unknown start dictionary across recurrent and Transformer controls."""

import torch
from torch import nn

from extension.flow import PathModel, STEP
from motifs.models import Sequence, Shared

from . import DIM, Task, dictionary

BASE = ("swiglu", "gru", "liquid")
PHYSICAL = ("linear", "mlp", "free", "orthogonal")
MODELS = (*BASE, "cfc", *(p + "_" + k for p in ("lift", "head", "orth") for k in BASE), *PHYSICAL)


class Encoder(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.mode = kind.split("_")[0]
        if self.mode in ("head", "lift"):
            self.net = PathModel(
                "token_" + kind.split("_")[1],
                width,
                features=4 if self.mode == "head" else DIM + 4,
                outputs=DIM if self.mode == "head" else 1,
            )
        else:
            self.net = Shared("full") if kind in PHYSICAL else Sequence(width, kind.split("_")[1])
            if self.mode == "mlp":
                self.map = nn.Sequential(
                    nn.Linear(4, 2 * width), nn.SiLU(), nn.Linear(2 * width, 4)
                )
            elif self.mode == "linear":
                self.map = nn.Linear(4, 4, bias=False)
            else:
                self.weight = nn.Parameter(torch.linalg.qr(torch.randn(DIM, 4))[0])

    def start(self, x):
        if self.mode in ("linear", "mlp"):
            return self.map(x)
        z = dictionary(x)
        if self.mode in ("head", "lift"):
            return z
        if self.mode == "free":
            return z @ self.weight
        q, r = torch.linalg.qr(self.weight)
        # Fix column signs to avoid a discontinuity when a Householder sign changes.
        return z @ (q * torch.where(r.diagonal() < 0, -1.0, 1.0))

    def forward(self, x):
        start = self.start(x[:, :1, :4])
        if self.mode == "head":
            p = self.net(torch.cat((x[..., 4:7], x[..., -1:] * STEP), -1))
            return (start * p).sum(-1, keepdim=True) * x[..., 7:8]
        masked = nn.functional.pad(start, (0, 0, 0, x.size(1) - 1))
        if self.mode == "lift":
            p = self.net(torch.cat((masked, x[..., 4:7], x[..., -1:] * STEP), -1))
            return p * x[..., 7:8]
        return self.net(torch.cat((masked, x[..., 4:]), -1))


def model(task, width, kind):
    if not isinstance(task, Task) or kind not in MODELS:
        raise ValueError(kind)
    if kind in (*BASE, "cfc"):
        return Sequence(width, kind)
    return Encoder(width, kind)
