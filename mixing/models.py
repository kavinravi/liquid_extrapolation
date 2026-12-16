"""General sequence controls and nested assumptions on the angular velocity."""

import math

import torch
from torch import nn

from extension.flow import STEP, PathModel
from readouts.models import Shear

from . import Task

GENERIC = (
    "swiglu",
    "gru",
    "liquid",
    "cfc",
    "affine",
    "delta",
    "standalone",
    "shear",
    "translation",
)
STRUCTURED = ("tied", "frozen", "free", "second", "phase", "tangent", "substeps", "field", "static")
MODELS = (*GENERIC, *STRUCTURED)


class General(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        if kind == "standalone":
            d = round(2.5 * width)
            self.net = nn.GRU(11, d, batch_first=True)
            self.head = nn.Linear(d, 4)
        else:
            shear = kind in ("shear", "translation")
            self.net = PathModel(
                "token_" + ("spiral" if shear else kind), width, features=11, outputs=4
            )
            if shear:
                self.net.cell = Shear(width, kind)

    def forward(self, x):
        first = torch.arange(x.size(1), device=x.device)[None, :, None] == 0
        start = x[..., :2]
        features = torch.cat(
            (first * start.cos(), first * start.sin(), x[..., 2:8], STEP * x[..., -1:]), -1
        )
        if isinstance(self.net, nn.GRU):
            out = self.head(self.net(features)[0])
        else:
            out = self.net(features)
        co, si = out.chunk(2, -1)
        query = x[..., 10:11]
        return math.sqrt(2) * ((co * query.cos() - si * query.sin()) * x[..., 8:10]).sum(
            -1, keepdim=True
        )


class Motion(nn.Module):
    """Hold one axis fixed. The state reads only the current command and its own angles."""

    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        if kind in ("field", "static"):
            self.net = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, 8))
        elif kind == "phase":
            self.weight = nn.Parameter(torch.zeros(4, 1))
        else:
            self.weight = nn.Parameter(torch.zeros(4, {"free": 4, "second": 8}.get(kind, 2)))

    def rate(self, angle, k, controls):
        c, s = angle.cos(), angle.sin()
        if self.kind in ("field", "static"):
            coefficients = self.net(torch.stack((c, s), -1)).unflatten(-1, (4, 2))
            return (coefficients[torch.arange(len(k), device=k.device), k] * controls).sum(-1)
        w = 4 * self.weight[k]
        u, v = controls.unbind(-1)
        if self.kind == "phase":
            a = angle + w[:, 0]
            return u * a.sin() + v * a.cos()
        if self.kind in ("free", "second"):
            y = (u * w[:, 0] + v * w[:, 1]) * s + (u * w[:, 2] + v * w[:, 3]) * c
            if self.kind == "second":
                y = (
                    y
                    + (u * w[:, 4] + v * w[:, 5]) * (2 * s * c)
                    + (u * w[:, 6] + v * w[:, 7]) * (c * c - s * s)
                )
            return y
        return w[:, 0] * (u * s + v * c) + w[:, 1] * (u * c - v * s)

    def states(self, x):
        z = initial = x[:, 0, :2]
        history = []
        for token in x.unbind(1):
            k = token[:, 2:6].argmax(1)
            axis = torch.stack((k < 2, k >= 2), -1).to(x.dtype)
            source = initial if self.kind in ("frozen", "static") else z
            angle = (source * axis).sum(-1)
            d = self.rate(angle, k, token[:, 6:8]) * token[:, -1]
            if self.kind in ("tangent", "substeps"):
                n = 1 if self.kind == "tangent" else 4
                d = n * torch.atan(d / n)
            z = z + (1 - axis) * d[:, None]
            history.append(z)
        return torch.stack(history, 1)

    def forward(self, x):
        return math.sqrt(2) * ((self.states(x) + x[..., 10:11]).cos() * x[..., 8:10]).sum(
            -1, keepdim=True
        )


def model(task, width, kind):
    if not isinstance(task, Task) or kind not in MODELS:
        raise ValueError(kind)
    if kind in GENERIC:
        return General(width, kind)
    return Motion(width, kind)
