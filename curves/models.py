"""Predict velocities without specifying the moving coordinate or the angular harmonics."""

import math
from itertools import product

import torch
from torch import nn

from extension.flow import STEP, PathModel

from . import Task

CELLS = ("swiglu", "liquid", "gru", "cfc")
CONTEXT = ("raw", "plane", "series")
EXTRA = ("full1", "full7", "cross1", "cross7", "gate7", "static7", "local7", "neural", "frozen")
MODELS = tuple(f"{m}_{k}" for m, k in product(CONTEXT, CELLS)) + EXTRA


def basis(z, frequencies):
    """The same derivative scale for each represented harmonic."""
    x = z[..., None] * frequencies
    trig = torch.stack((x.cos(), x.sin()), -1) / frequencies[:, None]
    return torch.cat((torch.ones_like(z[..., :1]), trig.flatten(-3)), -1)


def read(z, x):
    return math.sqrt(2) * ((z + x[..., 13:14]).cos() * x[..., 11:13]).sum(-1, keepdim=True)


class General(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.net = PathModel("token_" + kind, width, features=14, outputs=4)

    def forward(self, x):
        start = x[..., :2]
        first = torch.arange(x.shape[1], device=x.device)[None, :, None] == 0
        y = self.net(
            torch.cat(
                (start.cos() * first, start.sin() * first, x[..., 2:11], STEP * x[..., -1:]), -1
            )
        )
        a, b = y.chunk(2, -1)
        g = x[..., 13:14]
        return math.sqrt(2) * ((a * g.cos() - b * g.sin()) * x[..., 11:13]).sum(-1, keepdim=True)


class Velocity(nn.Module):
    """A contextual, local or tabulated coefficient tensor. All velocities use predicted states."""

    def __init__(self, width, kind, cell=None):
        super().__init__()
        self.kind = kind
        self.cross = kind in ("cross1", "cross7", "gate7")
        h = 1 if kind in ("plane", "full1", "cross1") else 7
        self.register_buffer("freq", torch.arange(1, h + 1, dtype=torch.float32))
        self.count = 1 + (2 if self.cross else 4) * h
        self.net = None
        if cell:
            self.net = PathModel("token_" + cell, width, features=5, outputs=10 * self.count)
            last = self.net.head[-1]
        elif kind == "local7":
            hidden = 2 * width
            self.net = nn.Sequential(
                nn.Linear(5, hidden), nn.SiLU(), nn.Linear(hidden, 10 * self.count)
            )
            last = self.net[-1]
        else:
            self.table = nn.Parameter(torch.zeros(4, 2, 5, self.count))
            if kind == "gate7":
                self.logits = nn.Parameter(torch.zeros(4, 2))
            return
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def weights(self, x):
        if self.net is not None:
            features = torch.cat((x[..., 2:6], STEP * x[..., -1:]), -1)
            return self.net(features).unflatten(-1, (2, 5, self.count))
        k = x[..., 2:6].argmax(-1)
        w = 4 * self.table
        if self.kind == "gate7":
            w = w * (2 * torch.softmax(4 * self.logits, -1))[:, :, None, None]
        return w[k]

    def forward(self, x):
        z = start = x[:, 0, :2]
        control = x[..., 6:11] * x[..., -1:]
        change = (self.weights(x) * control[..., None, :, None]).sum(-2)
        history = []
        for w in change.unbind(1):
            angle = start if self.kind == "static7" else z
            if self.cross:
                v = basis(angle.flip(1)[..., None], self.freq)
            else:
                v = basis(angle, self.freq)[:, None]
            z = z + (w * v).sum(-1)
            history.append(z)
        return read(torch.stack(history, 1), x)


class Field(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        d = 4 * width
        self.net = nn.Sequential(
            nn.Linear(8, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 10)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.live = kind == "neural"

    def forward(self, x):
        z = start = x[:, 0, :2]
        history = []
        for t in x.unbind(1):
            a = z if self.live else start
            W = self.net(torch.cat((t[:, 2:6], a.cos(), a.sin()), -1)).view(-1, 2, 5)
            z = z + (W * t[:, None, 6:11]).sum(-1) * t[:, -1:]
            history.append(z)
        return read(torch.stack(history, 1), x)


def model(task, width, kind):
    if not isinstance(task, Task) or kind not in MODELS:
        raise ValueError(kind)
    if kind in ("neural", "frozen"):
        return Field(width, kind)
    if "_" in kind:
        mode, cell = kind.split("_")
        return General(width, cell) if mode == "raw" else Velocity(width, mode, cell)
    return Velocity(width, kind)
