"""Scalar-output, switched systems. Predict from controls alone, without state feedback."""

import math
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from aliasing import BASE, SHIFTS, controls, rotate
from deformations import law
from extension import paths
from extension.flow import PathModel, STEP
from harness import TASKS, Task
from src.tasks import switching_step
from time_input import Embedding
from transport import compose

WORLDS = {"latent_low": 0, "latent_high": 1, "latent_cascade": None}
TIMES = {"inside": 1.0, **SHIFTS, "far": 4.5}


def simulate(u, m, d, seed, branch):
    q = v = u.new_zeros(len(u))
    measured = []
    if branch is not None:
        p = law(seed)
        h = (2 * m - 1) * (0.03 + 0.16 * p["shear"][m])
        decay = torch.exp(-p["rate"][m] * d)
        angle = p["omega"][m] * d + math.tau * branch * (d - d.round())
        center = u * p["gain"][m]
    for i in range(u.shape[1]):
        if branch is None:
            q, v = switching_step(q, v, u[:, i], m[:, i].double(), BASE * d[:, i])
        else:
            c, s = center[:, i], h[:, i]
            state = torch.stack((q, v - s * (q - c)), -1)
            q, v = rotate(state, c, decay[:, i], angle[:, i]).unbind(-1)
            v = v + s * (q - c)
        measured.append(q)
    return torch.stack((u, m, d * BASE), -1).float(), torch.stack(measured, 1).unsqueeze(-1).float()


@dataclass(frozen=True)
class ScalarTask(Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed is not None:
            raise ValueError("Each seed is a new training and evaluation block")
        offset = 1_660_000_000 + 4 * seed
        branch = WORLDS[self.name]
        bank = {"id": simulate(*controls(eval_size, offset + 1), seed, branch)}
        if train_size:
            bank["train"] = simulate(*controls(train_size, offset), seed, branch)
        u, m, d = controls(eval_size, offset + 2)
        for name, t in TIMES.items():
            bank[name] = simulate(u, m, torch.full_like(d, t), seed, branch)
        gen = torch.Generator().manual_seed(offset + 3)
        times = torch.randint(32, 65, d.shape, generator=gen).double() / 32
        bank["mixed"] = simulate(u, m, times, seed, branch)
        return bank


def summarize(predictions, targets):
    rows = {}
    for name, y in targets.items():
        err = predictions[name].astype(np.float64) - y
        rows[name] = dict(
            rmse=np.sqrt(np.mean(err**2)),
            zero=np.sqrt(np.mean(y.astype(np.float64) ** 2)),
            terminal=np.sqrt(np.mean(err[:, -1] ** 2)),
            peak=float(np.abs(predictions[name]).max()),
        )
    return rows


@contextmanager
def installed():
    tasks = {k: ScalarTask(k, "paths", 3, 1, "half", "rmse", BASE) for k in WORLDS}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


def transformer(task, width, *, model):
    net = PathModel("token_" + model, width)
    net.embed = Embedding(net.embed, task.dt_scale / STEP)
    return net


def predict(w, x, readout=None):
    u, m, dt = x.unbind(-1)
    k = dt * (32 / BASE)
    if not ((k >= 0) & (k == k.round()) & torch.isfinite(k) & ((m == 0) | (m == 1))).all():
        raise ValueError("Expected a binary mode and a duration on the 1/32 grid")
    if ((k == 31) | (k == 33)).all():
        mat = w[(k == 33).long(), m.long(), :-1]
    else:
        ticks, ids = k.long().unique(return_inverse=True)
        full = torch.stack([compose(w.double(), t) for t in ticks.tolist()])
        mat = full[ids, m.long(), :-1].to(w.dtype)
    z = w.new_zeros(len(x), w.shape[-1] - 1)
    result = []
    for a, drive in zip(mat.unbind(1), u.unbind(1), strict=True):
        z = (a * torch.cat((z, drive[:, None]), -1).unsqueeze(-2)).sum(-1)
        result.append(z[:, 0] if readout is None else (readout * z).sum(-1))
    return torch.stack(result, 1).unsqueeze(-1)


class Switched(nn.Module):
    """Learn an unrestricted transition per time and mode, exposing only the first coordinate."""

    def __init__(self, task, width, *, rank=2):
        super().__init__()
        if type(rank) is not int or rank < 1:
            raise ValueError("Expected a positive state dimension")
        init = torch.eye(rank + 1).repeat(2, 2, 1, 1)
        init[..., :-1, :-1] *= 0.55
        init[..., :-1, -1] = 0.15
        self.register_buffer("init", init)
        self.raw = nn.Parameter(0.005 * torch.randn(2, 2, rank, rank + 1))

    def matrices(self):
        return torch.cat((self.init[..., :-1, :] + 6 * self.raw, self.init[..., -1:, :]), -2)

    def forward(self, x):
        return predict(self.matrices(), x)
