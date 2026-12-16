"""Change the number of tokens while preserving the exact bank of measured physical paths."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

import planar
import readouts as r
from harness import TASKS

FAMILIES = ("linear", "coupled", "vortices")
DIRECTIONS = planar.DIRECTIONS
UNIFORM = (2, 2, 2, 2)
UNEVEN = (4, 2, 1, 1)
PAIRS = {
    "fixed": (UNIFORM, UNIFORM),
    "jitter": (UNEVEN, UNEVEN),
    "even": ((4, 4), (2, 2, 1, 1, 1, 1)),
    "adjacent": ((4, 2, 2), (4, 1, 1, 1, 1)),
}
TEST = {"seven": (2, 1, 1, 1, 1, 1, 1), "eight": (1,) * 8}
SPLITS = (*r.SPLITS, *TEST)


def partition(inputs, ticks, order):
    """Replace the four equal intervals of a held command using exact dyadic multiples."""
    n, width = order.shape
    if (
        n != len(inputs)
        or ticks.shape != order.shape
        or not np.all(ticks.sum(1) == 8)
        or not np.all(inputs[..., 2] == inputs[:, 0:1, 2])
        or not np.all(inputs[..., 4] == inputs[:, 0:1, 4])
    ):
        raise ValueError("Invalid held time partition")
    perm = np.where(ticks > 0, order, np.inf).argsort(1)
    t = np.take_along_axis(ticks, perm, 1)
    ends = (t > 0).sum(1) - 1
    z = np.zeros((n, width, 5), dtype="f")
    z[:, 0, :2] = inputs[:, 0, :2]
    z[..., 2] = inputs[:, 0:1, 2]
    z[np.arange(n), ends, 3] = 1
    z[..., 4] = t * (inputs[:, 0:1, 4] / 2)
    np.testing.assert_array_equal(z[..., 4].sum(1, dtype=float), inputs[..., 4].sum(1, dtype=float))
    return z


def teaching(seed, name, n):
    if n % 4 or n < 4:
        raise ValueError("Need complete groups of four")
    base = r.generate(seed, "train", n)
    rng = np.random.default_rng([56301, seed])
    # New starts on every record, but a shared command and time for each matched group.
    groups = rng.permutation(np.arange(n // 4) % 2)
    base[..., 2] = groups.repeat(4)[:, None]
    base[..., 4] = rng.uniform(0.25, 0.5, n // 4).repeat(4)[:, None]
    ticks = np.zeros((4, 6), dtype="f")
    for i, schedule in enumerate((UNIFORM, UNIFORM, *PAIRS[name])):
        ticks[i, : len(schedule)] = schedule
    assignment = np.tile(ticks, (n // 4, 1))
    x = partition(base, assignment, rng.random(assignment.shape))
    order = rng.permutation(n)
    return base[order], x[order]


def system(seed, family, direction):
    if family != "linear":
        return planar.system(seed, family, direction)
    a, b, sensor = planar.system(seed, "shear", direction)
    return (*[(*law[:4], np.zeros_like(law[4])) for law in (a, b)], sensor)


class Task(r.ReadoutTask):
    @property
    def length(self):
        return 6

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed not in (None, seed):
            raise ValueError("Each draw includes one system")
        _, family, direction, policy = self.name.split("_")
        law = system(seed, family, direction)
        bank = {}
        if train_size:
            base, x = teaching(seed, policy, train_size)
            values = planar.simulate(base, law)[1]
            y = np.zeros((*x.shape[:2], 1), dtype="f")
            y[np.arange(len(x)), x[..., 3].argmax(1), 0] = values
            bank["train"] = torch.from_numpy(x), torch.from_numpy(y)
        for k in SPLITS[1:]:
            if k in TEST:
                start = bank["id"][0].numpy()
                ticks = np.broadcast_to(np.array(TEST[k], dtype="f"), (len(start), len(TEST[k])))
                rng = np.random.default_rng([56307, seed])
                x = partition(start, ticks, rng.random(ticks.shape))
                values = bank["id"][1][:, -1, 0].numpy()
            else:
                x = r.generate(seed, k, eval_size)
                values = (
                    bank["mixed"][1][:, -1, 0].numpy()
                    if k == "fine"
                    else planar.simulate(x, law)[1]
                )
            y = np.zeros((*x.shape[:2], 1), dtype="f")
            y[:, -1, 0] = values
            bank[k] = torch.from_numpy(x), torch.from_numpy(y)
        return bank


@contextmanager
def installed():
    tasks = {
        name: Task(name, "measured", 5, 1, "seven", "rmse")
        for f in FAMILIES
        for d in DIRECTIONS
        for p in PAIRS
        for name in [f"retiming_{f}_{d}_{p}"]
    }
    with r.installed(), patch.dict(TASKS, tasks, clear=True):
        yield
