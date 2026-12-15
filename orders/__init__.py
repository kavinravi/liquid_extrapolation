"""Scalar readout from switched dissipative systems with varying hidden dimension."""

import math
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import torch
from torch import nn

from aliasing import BASE, controls
from extension import paths
from harness import TASKS, Task
from latent import TIMES, Switched, summarize

CASES = {
    f"order{n}_{kind}": (n, noise)
    for n in (1, 3, 4, 6)
    for kind, noise in (("clean", 0.0), ("noise", 0.01))
}


def draw(rank, seed):
    """Each mode mixes an independent set of rotations and a scalar if the rank is odd."""
    rng = torch.Generator().manual_seed(1_842_000_000 + 16 * seed + rank)

    def uniform(*shape):
        return torch.rand(*shape, generator=rng, dtype=torch.double)

    generators = []
    for mode in range(2):
        q = torch.linalg.qr(torch.randn(rank, rank, generator=rng, dtype=torch.double)).Q
        matrix = torch.zeros(rank, rank, dtype=torch.double)
        for i in range(0, rank, 2):
            a = 0.16 + 0.33 * uniform(1).item()
            matrix[i, i] = -a
            if i + 1 < rank:
                speed = 0.47 + 0.54 * (i // 2) + 0.30 * uniform(1).item() + 0.22 * mode
                if i == 0 and mode == 1:
                    speed += math.tau
                matrix[i + 1, i + 1] = -a
                matrix[i, i + 1], matrix[i + 1, i] = -speed, speed
        generators.append(q @ matrix @ q.T)
    center = uniform(2, rank) - 0.5
    center[:, 0] += 0.95
    return torch.stack(generators), center


def evolve(generator, center, x):
    drive, mode, duration = x.unbind(-1)
    if (
        not ((mode == 0) | (mode == 1)).all()
        or not (torch.isfinite(duration) & (duration >= 0)).all()
    ):
        raise ValueError("Invalid command")
    steps, index = (duration / BASE).unique(return_inverse=True)
    matrices = torch.matrix_exp(steps[:, None, None, None] * generator)
    mode = mode.long()
    state = center.new_zeros(len(x), center.shape[1])
    outputs = []
    for i in range(x.shape[1]):
        m = mode[:, i]
        c = drive[:, i, None] * center[m]
        a = matrices[index[:, i], m]
        state = c + (a @ (state - c).unsqueeze(-1)).squeeze(-1)
        outputs.append(state[:, :1])
    return torch.stack(outputs, 1)


@dataclass(frozen=True)
class OrderTask(Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed is not None:
            raise ValueError("The law and examples vary by seed")
        rank, noise = CASES[self.name]
        g, c = draw(rank, seed)
        offset = 1_836_000_000 + 5 * seed
        bank = {}

        def add(k, u, m, d):
            x = torch.stack((u, m, d * BASE), -1).float()
            y = evolve(g, c, x.double())
            if k == "train" and noise:
                gen = torch.Generator().manual_seed(offset + 4)
                y = y + noise * torch.randn(y.shape, generator=gen, dtype=y.dtype)
            bank[k] = x, y.float()

        if train_size:
            add("train", *controls(train_size, offset))
        add("id", *controls(eval_size, offset + 1))
        u, m, d = controls(eval_size, offset + 2)
        for k, t in TIMES.items():
            add(k, u, m, torch.full_like(d, t))
        rng = torch.Generator().manual_seed(offset + 3)
        add("mixed", u, m, torch.randint(32, 65, d.shape, generator=rng).double() / 32)
        return bank


@contextmanager
def installed():
    tasks = {k: OrderTask(k, "paths", 3, 1, "half", "rmse", BASE) for k in CASES}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


def known(task, width):
    return Switched(task, width, rank=CASES[task.name][0])


class Continuous(nn.Module):
    """Learn a skew part, a negative semidefinite part, and a center per mode."""

    def __init__(self, task, width, *, rank=8):
        super().__init__()
        self.factors = nn.Parameter(0.005 * torch.randn(2, 2, rank, rank))
        self.shift = nn.Parameter(0.005 * torch.randn(2, rank))
        self.register_buffer("eye", torch.eye(rank))

    def parameters_of_flow(self):
        a, b = 3 * self.factors
        b = b + 0.65 * self.eye
        return a - a.mT - b @ b.mT, 0.4 + 4 * self.shift

    def forward(self, x):
        return evolve(*self.parameters_of_flow(), x)
