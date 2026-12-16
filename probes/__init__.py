"""Train on short reference traces, then predict each channel's full response."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from basisfit import Basis
from cascade.integral import affine, transitions
from dwell import Interval
from extension import paths
from harness import TASKS
from harness.storage import require
from harness.tasks import Task
from plants import advance
from settling import stationary
from src.tasks import DIMS
from study.models import CLOCK

TASK_NAMES = ("probe_three", "probe_nine", "probe_noisy")
# Include the reference sample times and the fourth endpoint among all query knots.
TICKS = sorted(
    {
        325,
        650,
        975,
        1300,
        *range(50, 1900, 50),
        *range(1900, 2300, 25),
        *range(2300, 2401, 10),
    }
)
CHANNELS = 150


def simulate(levels, durations):
    """All reference channels in parallel. Rates are confined to data generation."""
    a, b = np.meshgrid(np.linspace(0.4, 6, 15), np.r_[0, np.linspace(1, 3.6, 9)])
    a, b = a.ravel(), b.ravel()
    y = z = 0
    data = []
    for u, t in zip(levels.T, durations.T, strict=True):
        y, z = advance("lag", y, z, u[:, None], 0, t[:, None], a, b)
        data.append(np.where(b, y, z))
    return np.stack(data, 1)


def observations(name, seed):
    require(name in TASK_NAMES, "Unknown reference design")
    times = np.array([0.325] if name == "probe_three" else [0.125, 0.225, 0.325])
    durations = np.repeat(times[:, None], 3, 1)
    z = simulate(np.ones_like(durations), durations)
    if name == "probe_noisy":
        # One noise draw per physical reading, retained in every derived label.
        z += np.random.default_rng([156121, seed]).uniform(-0.005, 0.005, z.shape)
    return times, z


def pack(levels, durations, labels=None):
    x = np.stack((levels, np.zeros_like(levels), durations), -1)
    if labels is None:
        labels = simulate(levels, durations)
    return torch.from_numpy(x.astype("f")), torch.from_numpy(labels.astype("f"))


def bank(name, seed, n):
    """All training trajectories use only linear combinations of the observed steps."""
    times, z = observations(name, seed)
    rng = np.random.default_rng([156122, seed])
    u = rng.uniform(-1, 1, (n, 3))
    j = rng.integers(len(times), size=n)
    changes = np.diff(u, prepend=0, axis=1)
    target = np.zeros((n, 3, CHANNELS))
    for k in range(3):
        target[:, k:] += changes[:, k, None, None] * z[j, : 3 - k]
    return pack(u, np.repeat(times[j, None], 3, 1), target)


class References(Task):
    @property
    def length(self):
        return 3

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        fixed = seed if case_seed is None else case_seed
        rng = np.random.default_rng([156123, fixed])
        u = rng.uniform(-1, 1, (eval_size, 3))
        data = dict(id=pack(u, np.full_like(u, 0.325)))
        # Two queries in each row also test suffix independence. The first is used.
        ticks = np.array(TICKS) / 1000
        one = np.stack([ticks, np.full_like(ticks, 0.325)], 1)
        data["one"] = pack(np.ones_like(one), one)
        dt = np.repeat(ticks[:, None] / 8, 8, 1)
        data["eight"] = pack(np.ones_like(dt), dt)
        # A common presentation at the four calibration holds.
        data["four"] = pack(
            np.array([[1] * 4, [-1] * 4, [1, 1, -0.69, 0.365], [1, -1, 1, -1]]),
            np.full((4, 4), 0.325),
        )
        if train_size:
            data["train"] = bank(self.name, seed, train_size)
        return data


def summarize(raw, targets):
    out = {}
    for name, y in targets.items():
        x = raw[name].astype(float)
        if name in ("one", "eight"):
            i = 0 if name == "one" else -1
            x, y = x[:, i], y[:, i]
        err = x - y
        out[name] = dict(
            rmse=float(np.mean(err**2) ** 0.5),
            zero=float(np.mean(y.astype(float) ** 2) ** 0.5),
            maximum=float(np.max(abs(err))),
        )
        if name in ("one", "eight"):
            out[name]["last"] = float(np.mean(err[-1] ** 2) ** 0.5)
            out[name]["late"] = float(np.mean(err[np.array(TICKS) > 975] ** 2) ** 0.5)
    return out


@contextmanager
def installed():
    tasks = {
        n: References(n, "paths", 3, CHANNELS, "one", "rmse", 0.25) for n in TASK_NAMES
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (5, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 0.25 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


class Forecaster(nn.Module):
    """Keep the existing Transformer. Fit all 150 components before calibration."""

    def __init__(self, task, width, *, cell, clock=False, anchor=False):
        super().__init__()
        if clock:
            self.model = Interval(
                task, width, rates="command", cell=cell, both=cell != "swiglu"
            )
        else:
            require(not anchor, "Anchoring needs an interval encoder")
            if cell == "two_stage":
                cell = dict(
                    factory="hybrids.cells:hybrid",
                    kwargs=dict(kind="TwoStage", placement="both"),
                )
            elif cell == "power":
                cell = dict(factory="retime:retime", kwargs=dict(rule="power"))
            self.model = Basis(task, width, spec=cell)
        self.model.output = nn.Linear(self.model.output.in_features, CHANNELS)
        self.anchor = anchor

    def forward(self, x):
        y = self.model.features(x)
        if self.anchor:
            y = x[..., :1] + (y - stationary(self.model, x))
        return y


class Filters(nn.Module):
    """Fit a unit-gain physical response per channel. No supplied rates or type."""

    def __init__(self, task, width, *, route):
        super().__init__()
        require(
            route in ("direct", "cascade", "mixed", "end", "signed"),
            "Unknown filter family",
        )
        self.route = route
        count = 1 if route == "direct" else 2 if route == "cascade" else 3
        self.theta = nn.Parameter(torch.randn(count, CHANNELS) * 0.1)
        self.register_buffer("center", torch.tensor([1.0, 1.4, 0.0])[:count, None])

    def forward(self, x):
        u, dt = x[..., :1], x[..., 2:3]
        p = self.center + 3 * self.theta
        a = F.softplus(p[0])
        if self.route == "direct":
            return affine(-torch.expm1(-a * dt), u)
        b = F.softplus(p[1])
        if self.route == "cascade":
            mix = 1.0
        elif self.route == "signed":
            mix = 0.5 + p[2]
        else:
            mix = p[2].sigmoid()
        _, gain, drive = transitions(
            a,
            u,
            b,
            2 * (1 - mix) * u,
            2 * mix,
            dt,
            route="target",
            rule="end" if self.route == "end" else "integral",
        )
        return affine(gain, drive)
