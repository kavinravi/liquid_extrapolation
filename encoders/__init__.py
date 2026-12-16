"""A switched physical system with four unknown nonlinear coordinates at reset."""

from contextlib import contextmanager
from itertools import combinations, product
from math import sqrt
from unittest.mock import patch

import numpy as np
import torch

import motifs
from harness import TASKS

DIM = 14
PAIRS = tuple(combinations(range(4), 2))
SPLITS = (*motifs.SPLITS, "outer", "joint")


def dictionary(x):
    """All orthonormal, nonconstant polynomials through degree two on the uniform cube."""
    stack = torch.stack if isinstance(x, torch.Tensor) else np.stack
    cat = torch.cat if isinstance(x, torch.Tensor) else np.concatenate
    cross = stack([x[..., i] * x[..., j] for i, j in PAIRS], -1)
    return cat((sqrt(3) * x, sqrt(5) / 2 * (3 * x * x - 1), 3 * cross), -1)


def projection(seed):
    return np.linalg.qr(np.random.default_rng([57981, seed]).normal(size=(DIM, 4)))[0]


def generate(seed, order, probe, split, n):
    inner = {"outer": "id", "joint": "probe"}.get(split, split)
    x = motifs.generate(seed, order, probe, inner, n)
    key = {
        "long": "probe",
        "early": "probe",
        "reverse": "probe",
        "swap": "id",
        "fine": "mixed",
    }.get(inner, inner)
    rng = np.random.default_rng([57983, seed, SPLITS.index(key)])
    raw = rng.uniform(-1, 1, (n, 4))
    if inner != split:
        raw = np.where(raw < 0, -1, 1) * (1.1 + 0.4 * np.abs(raw))
    x[:, 0, :4] = raw
    return x


def observe(x, law, rotation):
    data = x.astype(float)
    data[:, 0, :4] = dictionary(data[:, 0, :4]) @ rotation
    return motifs.observe(data, law)


class Task(motifs.Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed not in (None, seed):
            raise ValueError("Each draw has its own nonlinear map")
        _, system, order = self.name.split("_")
        law = motifs.system(seed, system)
        u = projection(seed)
        bank = {}
        for split in SPLITS:
            n = train_size if split == "train" else eval_size
            if n:
                x = generate(seed, motifs.ORDERS[order], law[-1], split, n)
                y = np.zeros((*x.shape[:2], 1), np.float32)
                y[:, -1, 0] = (
                    bank["mixed"][1][:, -1, 0].numpy() if split == "fine" else observe(x, law, u)
                )
                bank[split] = torch.from_numpy(x), torch.from_numpy(y)
        return bank


@contextmanager
def installed():
    tasks = {
        key: Task(key, "measured", 9, 1, "probe", "rmse")
        for a, d in product(motifs.SYSTEMS, motifs.ORDERS)
        for key in (f"encoders_{a}_{d}",)
    }
    with motifs.installed(), patch.dict(TASKS, tasks, clear=True):
        yield
