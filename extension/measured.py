"""A custom amplitude split of Schoukens' measured parallel Wiener-Hammerstein system."""

import os
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from study.run import file_hash

from .flow import STEP, PathModel

URL = "https://data.4tu.nl/file/5edca002-b132-4985-b8b9-2353c6e85292/2aaf0790-9ade-43d5-a718-39062524fc93"
SHA = "9d01efe9264a921f83b326ee72fdd1ba0e87063cb67265b750efb8e04a4b385d"
SCALE = 0.55
WINDOW = 64
WARM = 32
NAMES = ("low", "mid", "id", "a4", "a5")


@lru_cache(maxsize=1)
def load_arrays(filename):
    archive = Path(filename)
    if file_hash(archive) != SHA:
        raise ValueError("Unexpected benchmark checksum")
    levels = []
    with zipfile.ZipFile(archive) as z:
        for i in range(1, 6):
            with z.open(f"ParWHFiles/ParWHData_Estimation_Level{i}.csv") as stream:
                record = np.loadtxt(
                    stream, delimiter=",", skiprows=1, usecols=range(3, 43), dtype=np.float32
                )
            if record.shape != (32768, 40) or not np.isfinite(record).all():
                raise ValueError("Unexpected measurement matrix")
            levels.append(np.stack((record[:16384, :20].T, record[:16384, 20:].T), axis=-1))
    return torch.from_numpy(np.stack(levels))


def split_windows(a, seed, train_size, eval_size):
    if (
        not 0 < eval_size <= 992
        or eval_size % 4
        or train_size > 3 * 16 * (16384 - 512 - WINDOW + 1)
    ):
        raise ValueError("Sampling outside the fixed train / test support")

    def pair(window):
        u, y = window.split(1, -1)
        return torch.cat((u / SCALE, torch.full_like(u, STEP)), dim=-1), y.contiguous()

    starts = 16384 - 512 - WINDOW + 1
    g = torch.Generator().manual_seed(35_000_000 + seed)
    draw = torch.randperm(3 * 16 * starts, generator=g)[:train_size]
    amp = draw // (16 * starts)
    phase = draw // starts % 16
    idx = (draw % starts + 512)[:, None] + torch.arange(WINDOW)
    result = {"train": pair(a[amp[:, None], phase[:, None], idx])}
    for i, name in enumerate(NAMES):
        block = a[i, 16:, 512 : 512 + WINDOW * (eval_size // 4)]
        result[name] = pair(block.reshape(eval_size, WINDOW, 2))
    return result


def datasets(task, seed, train_size, eval_size):
    if task == "parwh_check":
        a = load_arrays(os.environ["PARWH_ZIP"])
        # Exercise the full logging path using only training levels and phases in this dry run.
        fixture = a[0:1, :1].expand_as(a)
        return split_windows(fixture, seed, train_size, eval_size)
    if task != "parwh":
        raise ValueError(task)
    return split_windows(load_arrays(os.environ["PARWH_ZIP"]), seed, train_size, eval_size)


def model(arm, cfg):
    return PathModel(arm, cfg["width"], features=2)


def summarize(predictions, targets):
    result = {}
    for key, y in targets.items():
        p = predictions[key]
        if p.shape != y.shape or p.shape[1:] != (WINDOW, 1):
            raise ValueError("Wrong measured output shape")
        sq = (p.astype(np.float64) - y) ** 2
        tail = sq[:, WARM:]
        phase = np.sqrt(tail.reshape(4, -1).mean(axis=1))
        rms = np.sqrt(tail.mean())
        ref = np.sqrt(np.mean(y[:, WARM:].astype(np.float64) ** 2))
        result[key] = dict(
            rmse=rms,
            relative=rms / ref,
            zero=ref,
            full=np.sqrt(sq.mean()),
            **{f"phase_{16 + i}": value for i, value in enumerate(phase)},
        )
    return result


def regressors(batch):
    x, y = batch
    window = x[..., 0].unfold(1, WARM, 1)[:, 1:]
    return window.reshape(-1, WARM).double(), y[:, WARM:].reshape(-1, 1).double()


def features(u, degree):
    parts = [torch.ones_like(u[:, :1])]
    parts.extend(u**p for p in range(1, degree + 1))
    return torch.cat(parts, 1)


def reference_fit(a, degree):
    # Every eligible sample in the training phases, same warm-up and output indices as the network.
    u = a[:3, :16, 512:, 0].reshape(-1, 16384 - 512).double() / SCALE
    y = a[:3, :16, 512:, 1].reshape(-1, 16384 - 512).double()
    dim = WARM * degree + 1
    gram = torch.zeros(dim, dim, dtype=torch.float64)
    rhs = torch.zeros(dim, 1, dtype=torch.float64)
    for row, label in zip(u, y, strict=True):
        f = features(row.unfold(0, WARM, 1)[1:], degree)
        gram += f.T @ f
        rhs += f.T @ label[WARM:, None]
    penalty = torch.eye(dim, dtype=gram.dtype) * gram.diag().mean() * 1e-6
    penalty[0, 0] = 0
    return torch.linalg.solve(gram + penalty, rhs)
