"""Damped rotations that agree exactly on training-grid observations."""

import math
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from harness import TASKS, Task
from src.tasks import DIMS
from study.models import CLOCK

BASE = 0.25
JITTER = 1 / 32
SHIFTS = {"near": 1.125, "half": 1.5, "double": 2.0}
COHORTS = {"clock_regular": None, "clock_low": 0, "clock_high": 1}


def rotate(h, u, decay, angle):
    q, v = h.unbind(-1)
    q = q - u
    c, s = angle.cos() * decay, angle.sin() * decay
    return torch.stack((u + c * q - s * v, s * q + c * v), -1)


def controls(n, seed):
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(n, 24, generator=g, dtype=torch.double) * 2 - 1
    m = torch.randint(2, u.shape, generator=g)
    d = 1 + JITTER * (2 * torch.randint(2, u.shape, generator=g) - 1).double()
    return u, m, d


def simulate(u, m, d, branch):
    rate = 0.18 + 0.20 * m.double()
    omega = 0.55 + 0.57 * m.double()
    decay = torch.exp(-rate * d)
    # Reduce integer turns first, so equal sampled dynamics are also bitwise equal.
    angle = omega * d + math.tau * branch * (d - d.round())
    history = [u.new_zeros(len(u), 2)]
    for args in zip(u.unbind(1), decay.unbind(1), angle.unbind(1), strict=True):
        history.append(rotate(history[-1], *args))
    states = torch.stack(history, 1)
    stimulus = torch.stack((u, m, d * BASE), -1)
    x = torch.cat((states[:, :-1], stimulus), -1)
    return x.float(), states[:, 1:].float()


@dataclass(frozen=True)
class ClockTask(Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        source = seed if case_seed is None else case_seed
        branch = COHORTS[self.name]

        def fitting(n, s):
            u, m, d = controls(n, s)
            if branch is None:
                d = torch.ones_like(d)
            return simulate(u, m, d, branch or 0)

        bank = {}
        if train_size:
            bank["train"] = fitting(train_size, 831_000_000 + 3 * seed)
        bank["id"] = fitting(eval_size, 831_000_001 + 3 * source)
        u, m, d = controls(eval_size, 831_000_002 + 3 * source)
        for name, t in SHIFTS.items():
            duration = torch.full_like(d, t)
            for b, label in enumerate(("low", "high")):
                bank[f"{name}_{label}"] = simulate(u, m, duration, b)
        return bank


@contextmanager
def installed():
    tasks = {
        name: ClockTask(name, "core", 5, 2, "half_high" if b else "half_low", "rollout", BASE)
        for name, b in COHORTS.items()
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {k: (5, 2) for k in tasks}),
        patch.dict(CLOCK, {k: BASE for k in tasks}),
    ):
        yield


class Phase(nn.Module):
    """Informed positive control. The known drive is the center and there are two modes."""

    def __init__(self, task, width, *, branch):
        super().__init__()
        if branch not in (0, 1):
            raise ValueError("Expected a declared phase branch")
        self.branch = branch
        self.raw = nn.Parameter(torch.tensor([[-0.5, 0.0], [-0.5, 0.0]]))

    def forward(self, x):
        u, m, dt = x[..., 2:].unbind(-1)
        d = dt / BASE
        rate, angle = self.raw[m.long()].unbind(-1)
        phase = math.pi * angle.tanh() * d + self.branch * math.tau * (d - d.round())
        return rotate(x[..., :2], u, torch.exp(-F.softplus(2 * rate) * d), phase)
