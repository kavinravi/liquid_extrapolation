"""Control where to combine a command with the current position."""

import math
from itertools import product

import torch
from torch import nn

from extension.flow import STEP, PathModel
from mixing.models import General, Motion

from . import Task, pack, transform, unpack

CELLS = ("swiglu", "liquid", "gru", "cfc")
MODES = ("raw", "reset", "cross", "sum", "fixed", "live")
MODELS = tuple(f"{v}_{k}" for v, k in product(MODES, CELLS)) + ("table_fixed", "table_live", "tied")


def trig(z):
    return torch.cat((z.cos(), z.sin()), -1)


def project(z, x):
    return math.sqrt(2) * ((z + x[..., 10:11]).cos() * x[..., 8:10]).sum(-1, keepdim=True)


def move(x, weights, live):
    """Each command has a learned map from 2 controls times 4 features to 2 velocities."""
    start = state = x[:, 0, :2]
    drive = x[..., 6:8] * x[..., -1:]
    field = (drive[..., None, :, None] * weights.unflatten(-1, (2, 2, 4))).sum(-2)
    history = []
    for matrix in field.unbind(1):
        state = state + (matrix * trig(state if live else start)[:, None]).sum(-1)
        history.append(state)
    return torch.stack(history, 1)


class Position(nn.Module):
    def __init__(self, width, mode, cell):
        super().__init__()
        self.mode = mode
        if mode == "table":
            self.table = nn.Parameter(torch.zeros(4, 16))
            self.live = cell == "live"
            return
        velocity = mode in ("fixed", "live")
        features = 5 if velocity else 11 if mode == "reset" else 43
        self.net = PathModel(
            "token_" + cell, width, features=features, outputs=16 if velocity else 2
        )
        nn.init.zeros_(self.net.head[-1].weight)
        nn.init.zeros_(self.net.head[-1].bias)

    def forward(self, x):
        selector = x[..., 2:6]
        dt = x[..., -1:]
        if self.mode == "table":
            weights = 4 * self.table[selector.argmax(-1)]
            z = move(x, weights, self.live)
        elif self.mode in ("fixed", "live"):
            weights = self.net(torch.cat((selector, STEP * dt), -1))
            z = move(x, weights, self.mode == "live")
        else:
            z = x[:, :1, :2]
            h = trig(z).expand(-1, x.size(1), -1)
            features = [h, x[..., 2:8]]
            if self.mode != "reset":
                tagged = selector[..., None] * x[..., None, 6:8]
                features.append((tagged[..., None] * h[..., None, None, :]).flatten(2))
            delta = self.net(torch.cat((*features, STEP * dt), -1))
            z = z + ((delta * dt).cumsum(1) if self.mode == "sum" else delta)
        return project(z, x)


class Pair(nn.Module):
    """The two trajectories have no communication before the supervised loss."""

    def __init__(self, net, focus):
        super().__init__()
        self.net = net
        self.focus = focus

    def forward(self, x):
        y = pack(self.net(unpack(x)))
        return transform(y) if self.training and self.focus else y


def model(task, width, kind):
    if not isinstance(task, Task) or kind not in MODELS:
        raise ValueError(kind)
    if kind == "tied":
        net = Motion(width, kind)
    else:
        mode, cell = kind.split("_")
        net = General(width, cell) if mode == "raw" else Position(width, mode, cell)
    return Pair(net, task.name.endswith("_focus"))
