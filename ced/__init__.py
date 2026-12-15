"""Coupled Electric Drives. Learn from one endpoint per five measured samples."""

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from scipy.io import loadmat
from torch import nn

from extension.flow import PathModel, STEP
from fractional import model
from harness import TASKS, Task, evaluation
from latent import summarize
from study.run import file_hash

SHA = "4379a002295891865ebbf9da15fd1ce253c4ba6586954db525ed6d63d8bb223e"
TRAIN, VALID = 50, 68
PERIOD = 0.1
RECORDS = ("1", "2", "3", "11", "12")


def read(start, stop, offsets):
    path = Path(os.environ["CED_ZIP"])
    if file_hash(path) != SHA:
        raise ValueError("Wrong Coupled Electric Drives archive")
    indices = np.asarray(offsets)
    if not 0 <= start < stop <= 500 or indices.min() < start or indices.max() >= 500:
        raise ValueError("Invalid data region")
    u, y = [], []
    with ZipFile(path) as z:
        for name, keys in [("DATAPRBS.MAT", RECORDS[:3]), ("DATAUNIF.MAT", RECORDS[3:])]:
            data = loadmat(z.open(name))
            for k in keys:
                u.append(data["u" + k][start:stop, 0])
                y.append(data["z" + k][indices, 0])
    return torch.from_numpy(np.stack(u)).double(), torch.from_numpy(np.stack(y)).double()


def encode(commands):
    if commands.ndim != 2 or commands.shape[1] % 5 or not commands.isfinite().all():
        raise ValueError("Expected complete blocks")
    u = commands.view(len(commands), -1, 5)
    if not (u == u[:, :, :1]).all():
        raise ValueError("Commands must be constant over five samples")
    return torch.stack([u[..., 0] / 2, torch.full_like(u[..., 0], PERIOD)], -1).float()


def estimation():
    u, y = read(0, 5 * VALID, np.arange(5, 5 * VALID + 1, 5))
    return encode(u), y.unsqueeze(-1).float()


@dataclass(frozen=True)
class DriveTask(Task):
    archive_sha256: str = SHA

    @property
    def length(self):
        return TRAIN

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if eval_size not in (4, 5) or (train_size != 4 and train_size % 5):
            raise ValueError("Use all five recordings or the four-record model check")
        x, y = estimation()
        bank = {"id": (x[:eval_size], y[:eval_size])}
        if train_size:
            idx = torch.arange(train_size) % 5
            bank["train"] = (x[idx, :TRAIN], y[idx, :TRAIN])
        return bank


def validation(predictions, targets):
    return summarize(*({k: v[:, TRAIN:] for k, v in d.items()} for d in (predictions, targets)))


TASK = DriveTask("drive_dev", "measured", 2, 1, "id", "rmse", PERIOD)


@contextmanager
def installed():
    with (
        patch.dict(TASKS, {TASK.name: TASK}, clear=True),
        patch.object(evaluation, "measured", SimpleNamespace(WARM=TRAIN, summarize=validation)),
    ):
        yield


class Drive(nn.Module):
    """A common signed preactivation and a choice of invariance to reversing the drive."""

    def __init__(self, task, width, *, kind, readout, local=False):
        super().__init__()
        if readout not in ("linear", "magnitude", "odd"):
            raise ValueError(readout)
        self.readout = readout
        if kind == "swiglu":
            self.net = PathModel("token_swiglu", width, features=2)
        else:
            self.net = model(task, width, kind=kind, local=local)
            self.net.embed = nn.Linear(1, width)

    def signed(self, x):
        dt = x[..., 1:] / PERIOD * STEP
        u = x[..., :1]
        if self.readout != "odd":
            return self.net(torch.cat((u, dt), -1))
        a, b = self.net(torch.cat((torch.cat((u, -u)), torch.cat((dt, dt))), -1)).chunk(2)
        return (a - b) * 0.5

    def forward(self, x):
        y = self.signed(x)
        return y if self.readout == "linear" else y.abs()
