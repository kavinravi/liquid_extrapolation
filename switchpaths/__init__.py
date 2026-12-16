"""Forecast and plan schedules far beyond three observations on a pair of sensors."""

from contextlib import contextmanager
from itertools import product
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cascade.integral import affine, transitions
from extension import paths
from harness import TASKS
from harness.storage import require
from harness.tasks import Task
from plants import advance
from probes import Forecaster
from scripts.return_witness import LEFT, MASS
from src.tasks import DIMS
from study.models import CLOCK

TASK_NAMES = ("modes_once", "modes_return", "modes_noisy")
SCALE = 24
N = 16
LEVELS = np.arange(25, 326, 50) / 1000


def readings(modes, times):
    """From rest, with a constant unit command. Shape [batch, time, L or R]."""
    w, a, c, b = np.transpose(LEFT)
    y = z = 0
    result = []
    for m, t in zip(modes.T, times.T, strict=True):
        both = np.stack([m, 1 - m], 1)
        rate = np.where(both[..., None], c, a) / 5
        y, z = advance("lag", y, z, 1, 0, t[:, None, None], rate, b / 5)
        result.append(np.where(b, y, z) @ (w / MASS))
    return np.stack(result, 1)


def pack(modes, times, noise=None):
    y = readings(modes, times)
    if noise is not None:
        y += noise
    gap = y[..., 0] - y[..., 1]
    if noise is None:
        # The two signals coincide on every history with fewer than two switches.
        gap[abs(gap) < 1e-14] = 0
    target = np.stack((y.mean(-1), SCALE * gap), -1)
    x = np.stack([np.ones_like(modes), modes, times], -1)
    return torch.from_numpy(x.astype("f")), torch.from_numpy(target.astype("f"))


def sample(name, seed, n, train=False):
    require(name in TASK_NAMES, "Unknown short experiment")
    rng = np.random.default_rng([157003, seed])
    words = np.array(
        [
            w
            for w in product(range(2), repeat=3)
            if name != "modes_once" or w[0] == w[1] or w[1] == w[2]
        ]
    )
    length = len(LEVELS)
    index = rng.integers(len(words) * length**3, size=n)
    i, left, m, right = np.unravel_index(index, (len(words), length, length, length))
    noise = None
    if train and name == "modes_noisy":
        # Reuse the same six errors whenever a whole reference experiment recurs.
        noise = rng.uniform(-0.005, 0.005, (len(words) * length**3, 3, 2))[index]
    return pack(words[i], LEVELS[np.stack([left, m, right], 1)], noise)


def tables():
    """The same canonical step responses, represented as three or 32 holds."""
    j, k = np.indices((N + 1, N + 1)).reshape(2, -1)
    count = np.stack([j, k, 2 * N - j - k], 1)
    m = np.tile([0, 1, 0], (len(count), 1))
    t = np.arange(2 * N)[None, :]
    many = ((j[:, None] <= t) & (t < (j + k)[:, None])).astype(int)
    return dict(
        coarse=pack(m, count * 0.05), fine=pack(many, np.full(many.shape, 0.05))
    )


class Schedules(Task):
    @property
    def length(self):
        return 3

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        fixed = seed if case_seed is None else case_seed
        rng = np.random.default_rng([157004, fixed])
        bank = dict(id=sample(self.name, fixed, eval_size), **tables())
        bank["probe"] = pack(np.array([[0, 1, 0], [1, 0, 1]]), np.full((2, 3), 0.325))
        # Off-grid three-step interpolation, balanced many-switch paths and a shorter control.
        bank["short"] = pack(
            rng.integers(2, size=(eval_size, 3)),
            rng.uniform(0.025, 0.325, (eval_size, 3)),
        )
        for name, n in (("sixteen", N), ("balanced", 2 * N)):
            mode = (rng.random((eval_size, n)).argsort(axis=1) < n // 2).astype(int)
            bank[name] = pack(mode, np.full(mode.shape, 0.05))
        alt = np.array([np.arange(2 * N) % 2, 1 - np.arange(2 * N) % 2])
        bank["alternating"] = pack(alt, np.full(alt.shape, 0.05))
        if train_size:
            bank["train"] = sample(self.name, seed, train_size, True)
        return bank


def decode(y):
    mean, gap = np.moveaxis(y.astype(float), -1, 0)
    return mean[..., None] + gap[..., None] * np.array([1, -1]) / (2 * SCALE)


def summarize(raw, targets):
    out = {}
    for name, truth in targets.items():
        y = decode(truth)
        error = decode(raw[name]) - y
        out[name] = dict(
            rmse=float(np.mean(error**2) ** 0.5),
            zero=float(np.mean(y**2) ** 0.5),
            final=float(np.mean(error[:, -1] ** 2) ** 0.5),
            gap=float(np.mean(np.diff(error[:, -1], axis=-1) ** 2) ** 0.5),
            maximum=float(abs(error).max()),
        )
    return out


@contextmanager
def installed():
    tasks = {
        n: Schedules(n, "paths", 3, 2, "balanced", "rmse", 0.25) for n in TASK_NAMES
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (5, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 0.25 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


class Model(Forecaster):
    """Use the original response networks with a mean and scaled contrast head."""

    def __init__(self, task, width, **kwargs):
        super().__init__(task, width, **kwargs)
        self.model.output = nn.Linear(self.model.output.in_features, 2)

    def forward(self, x):
        y = super().forward(x)
        return y - x[..., :1] * x.new_tensor([0.0, 1.0]) if self.anchor else y


def contrast(x, rates):
    """Extend a symmetric sum of separable return contrasts to every prefix.

    Each term uses two pairs of rates on cumulative mode times and one
    pair on the suffix. The correction when a zero arrives is the
    difference of the return table before and after sorting that zero.
    """
    m, dt = x[..., 1], x[..., 2]
    counts = torch.stack((1 - m, m), 1) * dt.unsqueeze(1)
    total = (counts @ x.new_ones(m.size(1), m.size(1)).triu()).transpose(1, 2)
    a, b, c = rates.unbind(0)

    def diff(t, p):
        return torch.exp(-t * p[0]) - torch.exp(-t * p[1])

    tx, ty = total.split(1, -1)
    h = (diff(tx, a) * diff(ty, b) + diff(ty, a) * diff(tx, b)) * 0.5
    before = torch.cat((torch.zeros_like(h[:, :1]), h[:, :-1]), 1)
    decay = torch.exp(-dt[..., None, None] * c)
    correction = (1 - m[..., None, None]) * (
        decay * before.unsqueeze(2) - h.unsqueeze(2)
    )
    state = torch.zeros_like(correction[:, 0])
    result = []
    for e, add in zip(decay.unbind(1), correction.unbind(1), strict=True):
        state = e * state + add
        result.append(state[:, 0] - state[:, 1])
    return torch.stack(result, 1)


class ReturnHead(Forecaster):
    """Use the same Transformer for the symmetric mean and contrast coefficients."""

    def __init__(self, task, width, *, cell):
        super().__init__(task, width, cell=cell, clock=True)
        self.model.output = nn.Linear(width, 1 + width)
        self.pairs = nn.Parameter(pair_init(width))

    def forward(self, x):
        other = torch.cat([x[..., :1], 1 - x[..., 1:2], x[..., 2:]], -1)
        a, b = super().forward(torch.cat([x, other])).chunk(2)
        y = (a + b) * 0.5
        gap = (contrast(x, F.softplus(self.pairs)) * y[..., 1:]).sum(-1, keepdim=True)
        return torch.cat([y[..., :1], gap], -1)


def pair_init(width):
    return torch.rand(3, 2, width) * 3 + torch.tensor([-1.0, 2.0])[:, None]


class Bank(nn.Module):
    """Controls with unknown rates. Use both labelings of the operating modes."""

    def __init__(self, task, width, *, rule):
        super().__init__()
        require(
            rule in ("direct", "shared", "free", "factor", "fixed"), "Unknown route"
        )
        self.rule = rule
        n = {"direct": 2, "free": 5}.get(rule, 4)
        # Initial rates spread across a broad time range. No component labels.
        self.raw = nn.Parameter(
            torch.rand(n, width) * 5 - 1, requires_grad=rule != "fixed"
        )
        self.weights = nn.Parameter(torch.zeros(width))
        if rule in ("factor", "fixed"):
            p = pair_init(width)
            self.pairs = nn.Parameter(p, requires_grad=rule != "fixed")
            self.read = nn.Linear(width, 1, bias=False)

    def forward(self, x):
        m = torch.cat([x[..., 1:2], 1 - x[..., 1:2]])
        dt = x[..., 2:3].repeat(2, 1, 1)
        u = torch.ones_like(dt)
        p = F.softplus(self.raw)
        a = p[0] + m * (p[1] - p[0])
        if self.rule == "direct":
            state = affine(-torch.expm1(-a * dt), u)
        else:
            b = p[2] if self.rule != "free" else p[2] + m * (p[4] - p[2])
            s, gain, drive = transitions(a, u, b, 0.0, 2.0, dt, route="target")
            state = torch.lerp(s, affine(gain, drive), self.raw[3].sigmoid())
        left, right = (state @ self.weights.softmax(0)).chunk(2)
        gap = SCALE * (left - right)
        if self.rule in ("factor", "fixed"):
            gap = self.read(contrast(x, F.softplus(self.pairs))).squeeze(-1)
        return torch.stack(((left + right) / 2, gap), -1)
