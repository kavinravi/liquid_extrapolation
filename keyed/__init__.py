"""Driven oscillators whose command amplitude must be retrieved from the prefix."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from extension import paths
from harness import TASKS
from latent import summarize
from phase import LAWS, PhaseTask, simulate

SIZE = 4
LOOKUP = np.array([2, 0, 3, 1])
WIDTH = SIZE + 3


def commands(x):
    """Only the simulator uses the hidden permutation. Values come from this example."""
    key = x[:, :SIZE, :SIZE]
    value = x[:, :SIZE, SIZE]
    memory = (key.transpose(0, 2, 1) @ value[..., None])[..., 0]
    ids = x[:, :, :SIZE].argmax(2)
    level = np.take_along_axis(memory, LOOKUP[ids], axis=1)
    return np.stack((level * x[:, :, -2], x[:, :, -1]), -1)


def evaluate(x, law):
    control = commands(x)
    if law != "wave":
        return simulate(control, law)
    z = np.zeros(len(x), complex)
    y = np.empty(x.shape[:2])
    for j, (u, h) in enumerate(control.astype(float).transpose(1, 2, 0)):
        p = abs(z - u) ** 2
        w = 0.93 + 0.95 * p + 0.075 * np.sin(4.4 * p)
        z = u + (z - u) * np.exp(1j * w * h)
        y[:, j] = z.real
    return y


def episodes(rng, n, mixed=False):
    x = np.zeros((n, 24, WIDTH), np.float32)
    x[:, :SIZE, :SIZE] = np.eye(SIZE)[rng.random((n, SIZE)).argsort(1)]
    x[:, :SIZE, SIZE] = rng.choice([-1.0, 1.0], (n, SIZE)) * rng.uniform(0.35, 0.6, (n, SIZE))
    x[:, SIZE:, -1] = rng.uniform(0.125, 0.25, (n, 24 - SIZE))
    k, q = rng.random((n, SIZE)).argsort(1)[:, :2].T
    x[np.arange(n), SIZE, k] = 1
    x[:, SIZE, -2] = 1
    x[:, SIZE, -1] = rng.uniform(0.8, 1.9, n)
    row = np.arange(n)[1::2] if mixed else np.arange(n)
    x[row, SIZE + 5, q[row]] = 1
    x[row, SIZE + 5, -2] = 0.5
    x[row, SIZE + 5, -1] = rng.uniform(0.4, 0.8, len(row))
    return x


class Recall(PhaseTask):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        bank = {}

        def add(name, x):
            y = evaluate(x, self.name.split("_")[1]).astype(np.float32)
            bank[name] = torch.from_numpy(x), torch.from_numpy(y[..., None])

        if train_size:
            add("train", episodes(np.random.default_rng([191282200, seed]), train_size, True))
        rng = np.random.default_rng([191282201, seed if case_seed is None else case_seed])
        add("id", episodes(rng, eval_size, True))
        base = episodes(rng, eval_size)
        dt = rng.uniform(0.125, 0.25, eval_size).astype(np.float32)

        def query(name, source, cut, scale, count):
            tail = np.zeros((eval_size, count, WIDTH), np.float32)
            tail[..., -1] = scale * dt[:, None]
            add(name, np.concatenate((source[:, : SIZE + cut], tail), axis=1))

        query("release", base, 1, 256, 1)
        for suffix, scale, count in (
            ("4", 16, 1),
            ("16", 64, 1),
            ("", 256, 1),
            ("256", 1024, 1),
            ("_steps", 1, 256),
        ):
            query("change" + suffix, base, 6, scale, count)
        repeat = base.copy()
        repeat[:, SIZE + 5, :SIZE] = repeat[:, SIZE, :SIZE]
        add("reuse", repeat)
        query("reuse_long", repeat, 6, 256, 1)
        return bank


@contextmanager
def installed():
    tasks = {
        "keyed_" + k: Recall("keyed_" + k, "paths", WIDTH, 1, "change", "terminal", 0.1875)
        for k in (*LAWS, "wave")
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
