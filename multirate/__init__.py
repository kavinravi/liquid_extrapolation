"""Fast commands, sparse labels. Only coarse responses enter the evaluator."""

import gzip
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from extension.flow import PathModel, STEP
from harness import TASKS, Task, evaluation
from latent import summarize
from study.run import file_hash

HISTORY = 48
RECORDS = {
    "dryer": (1000, "181d5b90a0bf4c2241b396333a9cec90db85666c26945e9b977bce7a65eda55b"),
    "exchanger": (4000, "9ceb12c4d6a18cae00ec2d0aed730de2bf86f9d1b9f4cc2187ca03bf9ffb1117"),
}


def rows(name):
    n, sha = RECORDS[name]
    path = Path(os.environ["DAISY_" + name.upper()])
    if file_hash(path) != sha:
        raise ValueError("Unexpected DaISy archive")
    with gzip.open(path) as f:
        data = [row.split() for row in f if row.strip()]
    if len(data) != n or any(len(row) != 2 + (name == "exchanger") for row in data):
        raise ValueError("Unexpected recording layout")
    if name == "exchanger" and any(float(row[0]) != i for i, row in enumerate(data, 1)):
        raise ValueError("Unexpected sample indices")
    return data


def development(data, k):
    if k not in (2, 4) or len(data) % (5 * k):
        raise ValueError("Invalid stride or data length")
    end = 3 * len(data) // 5
    stop = 4 * len(data) // 5
    u = np.array([float(row[-2]) for row in data])
    y = np.array([float(data[t][-1]) for t in range(k, stop + 1, k)])
    norm = u[:end].std(), y[: end // k].std()
    if not (np.isfinite(u).all() and np.isfinite(y).all() and min(norm) > 0):
        raise ValueError("Nonfinite or constant development series")
    u = (u - u[:end].mean()) / norm[0]
    center = y[: end // k].mean()
    return u, (y - center) / norm[1], center, norm[1]


def validation_ends(n, k, count=50):
    start = 3 * n // (5 * k) + 1
    stop = 4 * n // (5 * k)
    if not 2 <= count <= stop - start + 1:
        raise ValueError("Insufficient distinct validation endpoints")
    return k * np.linspace(start, stop, count, dtype=int)


def encode(windows, k):
    x = torch.as_tensor(windows, dtype=torch.float32).reshape(len(windows), HISTORY // k, k)
    return torch.cat((x, torch.full_like(x[..., :1], STEP)), dim=-1)


@dataclass(frozen=True)
class Sparse(Task):
    @property
    def stride(self):
        return self.input_dim - 1

    @property
    def length(self):
        return HISTORY // self.stride

    def series(self):
        return rows(self.name.split("_")[1])

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        k = self.stride
        u, y, _, _ = development(self.series(), k)

        def batch(ends):
            inputs = u[ends[:, None] + np.arange(-HISTORY, 0)]
            target = y[ends[:, None] // k + np.arange(-self.length, 0)]
            return encode(inputs, k), torch.from_numpy(target).unsqueeze(-1).float()

        bank = {"id": batch(validation_ends(len(u), k, eval_size))}
        if train_size:
            starts = np.arange(0, 3 * len(u) // 5 - HISTORY + 1, k)
            bank["train"] = batch(np.random.default_rng(seed).choice(starts, train_size) + HISTORY)
        return bank


def validation(predictions, targets):
    return summarize(*({k: v[:, -1:] for k, v in d.items()} for d in (predictions, targets)))


@contextmanager
def installed():
    tasks = {}
    for name in RECORDS:
        for k in (2, 4):
            key = f"sparse_{name}_{k}"
            tasks[key] = Sparse(key, "measured", k + 1, 1, "id", "rmse", STEP)
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(evaluation, "measured", SimpleNamespace(WARM=-1, summarize=validation)),
    ):
        yield


class Fast(nn.Module):
    """Apply a shared Transformer at every command, with loss at block ends only."""

    def __init__(self, task, width, *, kind, fine):
        super().__init__()
        self.fine = fine
        self.net = PathModel("token_" + kind, width, features=2 if fine else task.input_dim)

    def forward(self, x):
        if not self.fine:
            return self.net(x)
        k = x.size(-1) - 1
        u = x[..., :-1].reshape(len(x), -1, 1)
        events = torch.cat((u, x[..., -1:].repeat_interleave(k, 1)), dim=-1)
        return self.net(events)[:, k - 1 :: k]
