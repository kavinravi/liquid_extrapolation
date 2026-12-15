"""Two observationally identical full-step systems with different intermediate responses."""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from extension import paths
from extension.flow import PathModel, STEP
from harness import TASKS, Task
from latent import summarize
from scripts.root_floor import KNOTS, full

XS = np.array(KNOTS, dtype=float) / 16
YS = np.array([float(full(x)) for x in KNOTS]) / 16
N = 288


def transition(u, h):
    return np.where(u, 1 - np.interp(1 - h, XS, YS), np.interp(h, XS, YS))


def generate(size, length, seed, *, half=False, hold=False):
    if hold and (not half or length % 2):
        raise ValueError("Need pairs of half steps")
    rng = np.random.default_rng(seed)
    start = rng.random(size, dtype=np.float32)
    u = rng.integers(2, size=(size, length // 2 if hold else length))
    if hold:
        u = u.repeat(2, axis=1)
    x = np.zeros((size, length, 3), dtype=np.float32)
    x[:, 0, 0] = start
    x[:, :, 1] = u
    x[:, :, 2] = STEP / 2 if half else STEP
    a = b = start.astype(float)
    out = []
    for command in u.T:
        if half:
            a, b = transition(command, b), a
        else:
            a, b = transition(command, a), transition(command, b)
        out.append(np.stack((a, b), axis=-1))
    y = torch.from_numpy(np.stack(out, axis=1)).float()
    return torch.from_numpy(x), y[..., :1].contiguous(), y[..., 1:].contiguous()


@dataclass(frozen=True)
class LiftTask(Task):
    @property
    def length(self):
        return 16

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        bank = {}
        offset = 1_852_000_000 + 5 * (seed if case_seed is None else case_seed)
        if train_size:
            x, y, b = generate(train_size, self.length, 1_852_000_000 + 5 * seed)
            if not torch.equal(y, b):
                raise ValueError("Training worlds differ")
            bank["train"] = (x, y)
        for j, (key, length) in enumerate(
            (("id", 16), ("hold", 32), ("switch", 32), ("long", 128)), 1
        ):
            x, y, b = generate(eval_size, length, offset + j, half=key != "id", hold=key == "hold")
            if key == "id":
                if not torch.equal(y, b):
                    raise ValueError("ID worlds differ")
                bank[key] = (x, y)
            else:
                bank[key + "_a"] = (x, y)
                bank[key + "_b"] = (x.clone(), b)
        return bank


TASK = LiftTask("lifting", "paths", 3, 1, "id", "rmse", STEP)


@contextmanager
def installed():
    with (
        patch.dict(TASKS, {TASK.name: TASK}, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


def spline(slopes, u, x):
    """Integrate bounded slopes on a uniform grid, with reflection for the second command."""
    z = torch.where(u, 1 - x, x) * N
    i = z.long().clamp(0, N - 1)
    prefix = F.pad(slopes.cumsum(0), (1, 0))
    h = ((prefix[i] + (z - i) * slopes[i]) / N).clamp(0, 1)
    return torch.where(u, 1 - h, h)


class Learned(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in ("stable", "loose", "lift"):
            raise ValueError(kind)
        self.kind = kind
        self.weights = nn.Parameter(0.35 + 0.2 * torch.rand(N))

    def coordinates(self, x):
        slopes = self.weights.clamp(0, 2 if self.kind == "loose" else 1)
        h = g = x[:, 0, 0]
        y = []
        for token in x.unbind(1):
            u = token[:, 1] > 0.5
            unit = token[:, 2] > 0.75 * STEP
            if self.kind == "lift":
                a = spline(slopes, u, g)
                b = torch.where(unit, spline(slopes, u, h), h)
                h, g = torch.where(unit, b, a), torch.where(unit, a, b)
            else:
                a = spline(slopes, u, h)
                h = g = torch.where(unit, spline(slopes, u, a), a)
            y.append(torch.stack((h, g), dim=-1))
        return torch.stack(y, 1)

    def forward(self, x):
        return self.coordinates(x)[..., :1]


def model(task, width, *, kind):
    if task.name != "lifting":
        raise ValueError("Expected the lifting task")
    if kind in ("swiglu", "gru", "liquid"):
        return PathModel("token_" + kind, width)
    return Learned(kind)
