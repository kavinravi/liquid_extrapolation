"""Chronological task for the UCI 322 recordings. Only one reading starts a forecast."""

import os
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

import numpy as np
import torch

from harness import TASKS, evaluation
from harness.tasks import Task
from src.tasks import DIMS
from study.models import CLOCK
from study.run import metrics

ARRAY_SHA = "230ae2005622e782cc7869b4ae40026ef8825b22cb909a5a55dd5aab2e2a38a5"


@lru_cache(maxsize=1)
def load(path):
    from .record import fingerprint

    with np.load(path, allow_pickle=False) as f:
        arrays = dict(f)
    if fingerprint(arrays) != ARRAY_SHA:
        raise ValueError(
            "Wrong event file. Run python -m transients.record on the UCI archive."
        )
    return arrays


def normalized(data, mix, n):
    y = data[mix + "_y"].astype(float)
    train = y[:n, ::2]
    sd = train.std(axis=(0, 1))
    if not (sd > 0).all():
        raise ValueError("Missing channel variation")
    x = (y - train.mean(axis=(0, 1))) / sd
    u = data[mix + "_u"] / [600 if mix == "co" else 300, 20]
    return x.astype("f"), u.astype("f"), data[mix + "_time"]


def records(mix):
    from .record import RECORDS

    counts = RECORDS[mix][2]
    values = normalized(load(os.environ["ARRAY_FILE"]), mix, counts[0])
    return counts, values


def grids(scheme, n, gen):
    # Indices count nominal half seconds. Each cell spans six seconds.
    if scheme in ("longer", "logged"):
        return np.full((n, 8), 12, dtype=int)
    if scheme == "equal":
        return np.full((n, 24), 4, dtype=int)
    lengths = {"regular": [2, 4, 6], "uneven": [1, 1, 10]}[scheme]
    return gen.permuted(np.broadcast_to(lengths, (n, 8, 3)), axis=2).reshape(n, 24)


def encode(values, ids, steps, logged=False):
    y, u, time = values
    idx = ids[:, None]
    end = steps.cumsum(1)
    start = end - steps
    if (
        not (end[:, -1] == 96).all()
        or ((start < 24) & (end > 24)).any()
        or (steps <= 0).any()
    ):
        raise ValueError("Invalid hold")
    dt = (time[idx, end] - time[idx, start]) / 8 if logged else steps / 16
    command = u[idx, (start >= 24).astype(int)]
    x = np.concatenate([y[idx, start], command, dt[..., None]], -1).astype("f")
    return torch.from_numpy(x), torch.from_numpy(y[idx, end])


class ArrayTask(Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        (n, v, s), data = records(self.name.split("_")[1])
        if eval_size < max(v, s) and eval_size != 4:
            raise ValueError("Require full validation and test records")
        bank = {}
        if train_size:
            gen = np.random.default_rng([69301, seed])
            bank["train"] = encode(
                data, gen.integers(0, n, train_size), grids("regular", train_size, gen)
            )
        gen = np.random.default_rng([69302, 0 if case_seed is None else case_seed])
        val = np.arange(n, n + min(eval_size, v))
        bank["id"] = encode(data, val, grids("regular", len(val), gen))
        if not self.name.endswith("_cal"):
            test = np.arange(n + v, n + v + min(eval_size, s))
            for k in ("regular", "equal", "longer", "uneven", "logged"):
                bank[k] = encode(data, test, grids(k, len(test), gen), k == "logged")
        return bank


def scores(pred, y, path):
    result = metrics(pred, y, path)
    if y.shape[1] not in (8, 24):
        raise ValueError("Unexpected grid")
    stride = y.shape[1] // 8
    err = (path.double() - y)[:, 3 * stride - 1 :: stride].square().mean((1, 2))
    result["event"] = err.mean().sqrt().item()
    for i, part in enumerate(torch.tensor_split(err, min(8, len(err)))):
        result[f"group{i}"] = part.mean().sqrt().item()
    return result


@contextmanager
def installed():
    names = [
        "array_" + mix + suffix for mix in ("co", "methane") for suffix in ("", "_cal")
    ]
    tasks = {k: ArrayTask(k, "core", 19, 16, "id", "rollout", 0.25) for k in names}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {k: (19, 16) for k in tasks}),
        patch.dict(CLOCK, {k: t.dt_scale for k, t in tasks.items()}),
        patch.object(evaluation, "core_metrics", scores),
    ):
        yield
