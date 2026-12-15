"""Damped oscillators with a bounded pulse test that requires sensitivity to past commands."""

import math
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from extension import paths
from extension.flow import STEP
from harness import TASKS, Task
from latent import summarize as metrics

CASES = ("kick_linear", "kick_nonlinear")
CYCLES = (1, 4, 8, 12, 16, 24, 32, 48)


def law(seed, nonlinear):
    rng = np.random.default_rng(1_932_000_000 + seed)
    d, g, eta = rng.uniform([0.50, 1.25, 0.35], [0.65, 1.50, 1.0])
    return float(d), float(g), float(eta) if nonlinear else 0.0


def simulate(x, d, g, eta):
    """End each fixed quarter turn with an external pulse in the observed position."""
    u, m = x[..., :2].unbind(-1)
    scale = (g / d) ** (m - 0.5)
    q = v = torch.zeros_like(u[:, 0])
    y = []
    for kick, s in zip(u.unbind(1), scale.unbind(1), strict=True):
        decay = (d / (1 + eta * (s * q.square() + v.square() / s))).sqrt()
        q, v = kick + decay * v / s, -decay * s * q
        y.append(q)
    return torch.stack(y, 1).unsqueeze(-1)


def pulse(h, g, n, reverse=False):
    if h.ndim != 1 or type(n) is not int or n < 1:
        raise ValueError("Expected an amplitude vector and positive cycle count")
    x = h.new_zeros((len(h) * 2, 2 * n + 1, 3))
    x[:, 1::2, 1] = 1
    if reverse:
        x[:, :, 1] = 1 - x[:, :, 1]
    x[:, :, 2] = STEP
    x[:, 0, 0] = torch.cat([h, -h]) / g**n
    return x


def terminal(h, d, g, eta, n):
    scale = math.sqrt(g / d)
    k = eta * scale * (1 + g)
    return (-1) ** n * h / torch.sqrt(1 + k * h.square() * (1 - g ** (-2 * n)) / (g * g - 1))


@dataclass(frozen=True)
class PulseTask(Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed is not None or eval_size % 2:
            raise ValueError("Use paired examples from a law drawn for each seed")
        params = law(seed, self.name == CASES[1])
        offset = 1_922_000_000 + 4 * seed

        def samples(n, length, subseed):
            rng = torch.Generator().manual_seed(offset + subseed)
            x = torch.rand((n, length, 3), generator=rng, dtype=torch.double)
            x[..., 0] = 1.2 * (x[..., 0] - 0.5) * (x[..., 2] >= 0.35)
            x[..., 1] = (x[..., 1] > 0.5).double()
            x[..., 2] = STEP
            return record(x)

        def record(x):
            a = x.float()
            return a, simulate(a.double(), *params).float()

        bank = {"id": samples(eval_size, 24, 1), "long": samples(eval_size, 97, 2)}
        if train_size:
            bank["train"] = samples(train_size, 24, 0)
        rng = torch.Generator().manual_seed(offset + 3)
        h = 0.20 + 0.35 * torch.rand(eval_size // 2, generator=rng, dtype=torch.double)
        for n in CYCLES:
            key = f"pulse{n}"
            bank[key] = record(pulse(h, params[1], n))
            target = terminal(h, *params, n)
            torch.testing.assert_close(
                bank[key][1][:, -1, 0].double(), torch.cat([target, -target]), rtol=2e-7, atol=0
            )
        for n in (16, 32, 48):
            bank[f"reverse{n}"] = record(pulse(h, params[1], n, True))
        return bank


@contextmanager
def installed():
    tasks = {k: PulseTask(k, "paths", 3, 1, "pulse32", "terminal", STEP) for k in CASES}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", metrics),
    ):
        yield


class Oscillator(nn.Module):
    """Small physics controls. Only the variable-metric variant can grow after a switch."""

    def __init__(self, task, width, *, vary=True, nonlinear=True):
        super().__init__()
        self.d = nn.Parameter(torch.zeros(()))
        if vary:
            self.g = nn.Parameter(torch.zeros(()))
        if nonlinear:
            self.eta = nn.Parameter(torch.zeros(()))

    def values(self):
        d = (self.d * 4).sigmoid()
        g = 2 * (self.g * 4).sigmoid() if hasattr(self, "g") else d
        eta = 2 * (self.eta * 4 - 1).sigmoid() if hasattr(self, "eta") else 0.0
        return d, g, eta

    def forward(self, x):
        return simulate(x, *self.values())


class Switched(nn.Module):
    """Unconstrained mode matrices with optional learned quadratic damping."""

    def __init__(self, task, width, *, nonlinear=False):
        super().__init__()
        self.a = nn.Parameter(0.05 * torch.randn(2, 2, 2))
        if nonlinear:
            self.scale = nn.Parameter(torch.zeros(2, 2))

    def forward(self, x):
        u, m = x[..., 0], x[..., 1].long()
        a = (4 * self.a)[m]
        damping = ((4 * self.scale - 1).exp())[m] if hasattr(self, "scale") else None
        state = x.new_zeros(len(x), 2)
        values = []
        for j in range(x.shape[1]):
            z = (a[:, j] * state[:, None, :]).sum(-1)
            if damping is not None:
                z = z * torch.rsqrt(1 + (state.square() * damping[:, j]).sum(-1, keepdim=True))
            state = z + torch.stack((u[:, j], torch.zeros_like(u[:, j])), -1)
            values.append(state[:, :1])
        return torch.stack(values, 1)
