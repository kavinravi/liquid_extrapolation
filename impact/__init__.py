"""Same-label-budget paired command training, with response and absolute scores."""

from contextlib import contextmanager
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import mixing as m
import readouts
from harness import TASKS, evaluation

DESIGNS = ("iid", "paired", "focus")
PANELS = tuple(f"{a}_{b}" for a, b in product(m.AMPLITUDES, DESIGNS))
LENGTHS = dict(two=2, id=4, eight=8, mixed=16, m32=32)
SPLITS = (*LENGTHS, "fine", "other", "joint")


def transform(y):
    """Increase the relative squared weight of the difference by nine."""
    return (2 * y - y.flip(-1)) / np.sqrt(5.0)


def pack(x):
    return x.unflatten(0, (-1, 2)).transpose(1, 2).flatten(-2)


def unpack(x):
    return x.unflatten(-1, (2, -1)).transpose(1, 2).flatten(0, 1)


def paths(seed, train, n, length, level, shared):
    x = m.generate(seed, train, 2 * n, length, m.AMPLITUDES[level])
    if shared:
        x[1::2, 0, :2] = x[::2, 0, :2]
        x[1::2, -1, 8:11] = x[::2, -1, 8:11]
    return x


class Task(m.Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed not in (None, seed):
            raise ValueError("Training and test phases must agree")
        _, level, design = self.name.split("_")
        other = "strong" if level == "mild" else "mild"
        full = paths(seed, False, eval_size, 32, level, True)
        changed = paths(seed, False, eval_size, 32, other, True)
        xs = {}
        if train_size:
            xs["train"] = paths(seed, True, train_size, self.length, level, design != "iid")
        xs.update({k: m.prefix(full, n) for k, n in LENGTHS.items()})
        xs.update(
            fine=m.prefix(full, 16, 2), other=m.prefix(changed, 4), joint=m.prefix(changed, 16)
        )
        bank = {}
        for key, x in xs.items():
            y = torch.zeros(len(x) // 2, x.shape[1], 2)
            value = m.reference(x, m.phases(seed))
            if key == "train":
                value += m.noise(seed, len(x))
            y[:, -1] = torch.from_numpy(value.reshape(-1, 2))
            if key == "train" and design == "focus":
                y = transform(y)
            bank[key] = pack(torch.from_numpy(x)), y
        return bank


def summarize(predictions, targets):
    result = readouts.summarize(predictions, targets)
    for k, y in targets.items():
        truth, fit = (np.diff(a[:, -1].astype(float), axis=1) for a in (y, predictions[k]))
        power = np.mean(truth**2) / 2
        if power <= 0:
            raise ValueError("No change between words")
        result[k].update(
            power=power,
            sensitivity=np.mean(fit**2) / 2,
            response=1 - np.mean((truth - fit) ** 2) / (2 * power),
        )
    return result


@contextmanager
def installed():
    tasks = {
        n: Task(n, "measured", 24, 2, "mixed", "rmse") for n in ("impact_" + k for k in PANELS)
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(evaluation, "measured", SimpleNamespace(WARM=-1, summarize=summarize)),
    ):
        yield
