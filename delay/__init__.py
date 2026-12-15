"""Continuous transport with one unit of delay, sampled on changing command grids."""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from extension import paths
from extension.flow import PathModel
from harness import TASKS, Task
from latent import summarize


def signs(rng, n, q):
    return 2 * rng.integers(2, size=(n, q)) - 1


def durations(rng, n, q, jitter):
    knots = 8 * np.arange(q + 1) + np.zeros((n, 1), dtype=int)
    knots[:, 1:-1] += rng.integers(-3, 4, (n, q - 1)) * jitter
    return np.diff(knots, axis=1)


def example(x, b, left, right):
    """Scan 8q uniform phase positions, then sample only the true boundaries."""
    n, q = x.shape
    ticks = 8 * q
    cuts = np.concatenate((left, right), axis=1)
    if (cuts < 1).any() or any((u.sum(1) != ticks).any() for u in (left, right)):
        raise ValueError("Invalid partition")
    z = np.zeros((n, 2 * q, 3), dtype=np.float32)
    z[:, :q, 0], z[:, q:, 1], z[:, :, 2] = x, b, cuts / ticks
    profile = np.repeat(x, left.ravel()).reshape(n, ticks)
    query = np.repeat(b, right.ravel()).reshape(n, ticks)
    increments = np.concatenate((2 * profile, profile * (query - 2)), axis=1)
    y = np.take_along_axis(increments.cumsum(1), cuts.cumsum(1) - 1, axis=1) / (4 * ticks)
    return torch.from_numpy(z), torch.from_numpy(y[..., None]).float()


def generate(n, q, seed, jitter=False):
    rng = np.random.default_rng(seed)
    if jitter == "mixed":
        jitter = rng.integers(2, size=(n, 1))
    return example(
        signs(rng, n, q),
        signs(rng, n, q),
        durations(rng, n, q, jitter),
        durations(rng, n, q, jitter),
    )


@dataclass(frozen=True)
class DelayTask(Task):
    @property
    def length(self):
        return 16

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        d = {}
        origin = 1_862_000_000
        if train_size:
            d["train"] = generate(train_size, 8, origin + seed * 8, "mixed")
        offset = origin + (seed if case_seed is None else case_seed) * 8
        x, y = d["id"] = generate(eval_size, 8, offset + 1, "mixed")
        for j, q in enumerate((16, 32, 64), 2):
            d[f"q{q}"] = generate(eval_size, q, offset + j)
        d["jitter64"] = generate(eval_size, 64, offset + 5, True)
        write = d["q64"][0][:, :64, 0].numpy().astype(int)
        fixed = np.full_like(write, 8)
        d["same"] = example(write, write, fixed, fixed)
        d["opposite"] = example(write, -write, fixed, fixed)
        u, v = (
            x[:, sl, j].numpy().astype(int).repeat(8, axis=1)
            for sl, j in [(slice(8), 0), (slice(8, None), 1)]
        )
        a, b = (
            (x[:, :, 2].numpy() * 64)
            .astype(int)
            .repeat(8, axis=1)
            .reshape(eval_size, 2, 64)
            .transpose(1, 0, 2)
        )
        d["subdivide"] = example(u, v, a, b)
        if not torch.equal(d["subdivide"][1][:, 7::8], y):
            raise ValueError("Subdivision changed the response")
        return d


TASK = DelayTask("delay", "paths", 3, 1, "q64", "rmse", 0.125)


@contextmanager
def installed():
    with (
        patch.dict(TASKS, {TASK.name: TASK}, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


def delayed(x, lag):
    """Mean write signal on each interval shifted backward by lag, with zero prehistory."""
    write, _, dt = x.unbind(-1)
    end = dt.cumsum(1)
    start = end - dt
    hi = torch.minimum(end.unsqueeze(2) - lag, end.unsqueeze(1))
    lo = torch.maximum(start.unsqueeze(2) - lag, start.unsqueeze(1))
    area = (hi - lo).clamp_min(0).bmm(write.unsqueeze(2)).squeeze(2)
    return area / dt.clamp_min(torch.finfo(x.dtype).tiny)


class Integral(nn.Module):
    def __init__(self, kind, width, history):
        super().__init__()
        if history not in ("zero", "fixed", "learned"):
            raise ValueError(history)
        self.history = history
        self.kind = kind
        if kind == "linear":
            self.rates = nn.Parameter(torch.empty(3).uniform_(-0.1, 0.1))
        elif kind == "local":
            self.net = nn.Sequential(
                nn.Linear(3, width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, 1),
            )
        else:
            self.net = PathModel("token_" + kind, width, features=4)
        if history == "learned":
            direction = 1 if torch.rand(()) > 0.5 else -1
            self.shift = nn.Parameter(1 + direction * torch.empty(()).uniform_(0.075, 0.15))

    def forward(self, x):
        u, b, dt = x.unbind(-1)
        lag = self.shift.clamp(0.6, 1.4) if self.history == "learned" else 1.0
        z = torch.zeros_like(u) if self.history == "zero" else delayed(x, lag)
        if self.kind == "linear":
            p, q, r = self.rates
            rate = p * u + q * z + r * b * z
        elif self.kind == "local":
            rate = self.net(torch.stack((u, b, z), -1)).squeeze(2)
        else:
            rate = self.net(torch.stack((u, b, z, dt), -1)).squeeze(2)
        return (rate * dt).cumsum(1).unsqueeze(-1)


def model(task, width, *, kind, history=None):
    if task.name != "delay":
        raise ValueError("Expected the delay task")
    return PathModel(kind, width) if history is None else Integral(kind, width, history)
