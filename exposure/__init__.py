"""Held-command interval means from competing recurrent sublayers."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from delay import signs
from extension import paths
from extension.flow import PathModel
from harness import TASKS, Task
from latent import summarize
from pulses.systems import H, LAWS, truth
from scripts.clock_witness import schedules


class MeanTask(Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        def draw(rng, n, length, dt):
            x = np.ones((n, length, 3), dtype=np.float32)
            x[..., 0] = rng.uniform(-1, 1, (n, length))
            x[..., 2] = dt
            return x

        rng = np.random.default_rng([1_864_000_001, seed if case_seed is None else case_seed])
        data = {}
        if train_size:
            data["train"] = draw(np.random.default_rng([1_864_000_000, seed]), train_size, 24, H)
        x = data["id"] = draw(rng, eval_size, 24, H)
        data["twice"] = draw(rng, eval_size, 48, H / 2)
        data["four"] = draw(rng, eval_size, 96, H / 4)
        data["held"] = x.repeat(4, 1)
        data["held"][..., 2] /= 4
        data["slow"] = x.copy()
        data["slow"][..., 2] *= 2
        data["long"] = np.concatenate((x, draw(rng, eval_size, 72, H)), 1)
        data["persistent"] = x.copy()
        data["persistent"][..., 0] = signs(rng, eval_size, 4).repeat(6, 1)
        data["order"] = schedules().astype(np.float32)
        law = self.name.removeprefix("exposure_")
        return {
            name: (
                torch.from_numpy(v[..., ::2].copy()),
                torch.from_numpy(truth(v, law) - 1).float().unsqueeze(-1),
            )
            for name, v in data.items()
        }


@contextmanager
def installed():
    worlds = {
        f"exposure_{k}": MeanTask(f"exposure_{k}", "paths", 2, 1, "four", "rmse", H) for k in LAWS
    }
    with (
        patch.dict(TASKS, worlds, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


def other(x):
    return x.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)


def affine(scale):
    change = -torch.expm1(-scale)
    mean = change / torch.where(scale == 0, 1.0, scale)
    return (-scale).exp(), torch.where(scale == 0, 1.0, mean)


def paired(m, a, b, dt):
    diag = a + b
    det = a * other(diag) + b * other(a)
    center = (other(diag) * (a * m) + b * other(a * m)) / det
    gap = ((diag - other(diag)).square() + 4 * b * other(b)).sqrt()
    hi = (diag + other(diag) + gap) * 0.5
    lo = det / hi
    weights = []
    for f, g in zip(affine(lo * dt), affine(hi * dt), strict=True):
        slope = (g - f) / gap
        weights.extend((f + slope * (diag - lo), -slope * b))
    return center, *weights


def evolve(m, a, b, dt, rule):
    """Return terminal state and emitted sequence. Coefficients are constant within each step."""
    if rule == "pair":
        params = paired(m, a, b, dt)
    elif rule == "diag":
        params = (m, *affine((a + b * m.square()) * dt))
    elif rule in ("feedback", "end"):
        scale, beta = a * dt, b / a
        params = (m, scale, beta.sqrt(), -beta * torch.expm1(-2 * scale))
    else:
        raise ValueError(rule)
    h = torch.zeros_like(m[:, 0])
    values = []
    for center, *args in zip(*(z.unbind(1) for z in params), strict=True):
        e = h - center
        if rule == "pair":
            f, g, p, q = args
            neighbor = other(e)
            final, mean = f * e + g * neighbor, p * e + q * neighbor
        elif rule == "diag":
            f, p = args
            final, mean = f * e, p * e
        else:
            s, r, c = args
            change = -torch.expm1(-s - 0.5 * torch.log1p(c * e.square()))
            final = e * (1 - change)
            mean = final
            if rule == "feedback":
                angle = torch.atan(r * e * change / (1 + r.square() * e * final))
                area = angle / (r * torch.where(s == 0, 1.0, s))
                mean = torch.where(s == 0, e, area)
        h = center + final
        values.append(center + mean)
    return h, torch.stack(values, 1)


class Integrator(nn.Module):
    def __init__(self, width, *, rule, direct=False):
        super().__init__()
        if width < 2 or width % 2:
            raise ValueError("Expected positive even width")
        self.rule = rule
        hidden = 3 * width // 2
        self.net = nn.Sequential(
            nn.Linear(1 if direct else width, hidden), nn.SiLU(), nn.Linear(hidden, 3 * width)
        )

    def forward(self, x, dt):
        m, a, b = self.net(x).chunk(3, -1)
        a = 0.1 + 12 * (a - 1.7).sigmoid()
        b = 0.05 + 12 * (b - 1.1).sigmoid()
        return evolve(m.tanh(), a, b, dt, self.rule)[1]


class Direct(nn.Module):
    def __init__(self, width, rule, nonlinear):
        super().__init__()
        self.cell = Integrator(width, rule=rule, direct=True)
        if nonlinear:
            self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        else:
            self.head = None
            self.weights = nn.Parameter(torch.zeros(width))
            self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        y = self.cell(x[..., :1], x[..., 1:])
        if self.head is not None:
            return self.head(y)
        return 0.9 * self.gain.sigmoid() * (y * self.weights.softmax(0)).sum(-1, keepdim=True)


def model(task, width, *, kind):
    if not isinstance(task, MeanTask):
        raise ValueError("Expected a mean response task")
    view, rule = kind.split("_", 1)
    if view in ("direct", "mlp"):
        return Direct(width, rule, view == "mlp")
    return PathModel(kind, width, features=2)
