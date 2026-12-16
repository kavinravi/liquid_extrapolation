"""Compare raw and normalized early trends within exactly the same fitted model."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from scipy.special import gammainc
import torch
from torch import nn

from extension import paths
from harness import TASKS
from harness.storage import require
from harness.tasks import Task
from joint import LAWS, NOISE, SCALE, TIMES, Predictor
from src.tasks import DIMS
from study.models import CLOCK

TASK_NAMES = ("share_signed", "share_folded")
STUDIES = {"share_a": range(132197, 132213), "share_b": range(132366, 132382)}
GROUPS = ("usual", "shift", "delay", "compound", "novel", "half", "double")
RULES = ("raw30", "raw375", "ratio30", "ratio375")
GEOMETRIES = ("equal", "scaled", "log", "local")
RATIO_SCALE = 1.25


def responses(k, d, s, f, c, *, novel, train):
    times = TIMES[:3] if train else TIMES
    t = np.column_stack((np.broadcast_to(times, (len(c), len(times))), c))
    age = t - np.broadcast_to(d, c.shape)[:, None]

    def profile(rate):
        u = rate[:, None] * age
        return u**k / (1 + u**k) if novel else gammainc(k, u)

    a, b = profile(f), profile(s)
    g = b[:, -1:] / a[:, -1:]
    a, b = a[:, :-1], b[:, :-1]
    diff = g * a - b
    match = diff[:, 1:2] / (a[:, 1:2] - b[:, 1:2])
    stable = match * (a - b)
    require(
        (diff[:, :3] > 0).all()
        and (stable > 0).all()
        and (match < g).all()
        and (train or (diff[:, -1] < 0).all()),
        "Unmatched signs",
    )
    np.testing.assert_allclose(diff[:, 1], stable[:, 1], rtol=0, atol=1e-14)
    stable[:, 1] = diff[:, 1]
    return ((g * a + b, diff), (match * (a + b), stable))


def population(seed, n, group="usual", train=False):
    """Use the same noisy differential reading across orders, even on new delays."""
    require(
        n > 0 and group in GROUPS[:5] and (not train or group == "usual"),
        "Wrong design",
    )
    shift = group in ("shift", "compound")
    delayed = group in ("delay", "compound")
    rng = np.random.default_rng(
        [977100 if train else 977101 + int(shift) + 2 * int(delayed), seed]
    )
    bounds = (
        ((0.8, 1.1), (4.6, 5.4), (0.57, 0.67))
        if shift
        else ((1.1, 2), (2.8, 4.6), (0.43, 0.57))
    )
    params = [rng.uniform(a, b, n) for a, b in bounds]
    noise = rng.normal(scale=NOISE, size=(n, 2))
    laws = LAWS.values()
    if delayed:
        delay = rng.uniform(0.02, 0.18, n)
        laws = [(k, delay) for k in (1, 2, 3)]
    if train:
        design = rng.integers(0, 8, n)
        sign = rng.choice([-1.0, 1.0], n)
        inputs = np.empty((n, 2))
        y = np.empty((n, 6))
    rows = []
    for j, (k, d) in enumerate(laws):
        for i, (a, b) in enumerate(
            responses(k, d, *params, novel=group == "novel", train=train)
        ):
            if train:
                mask = design == 2 * j + i
                inputs[mask, 0] = a[mask, 1]
                inputs[mask, 1] = sign[mask] * b[mask, 1]
                y[mask] = sign[mask, None] * np.column_stack(
                    (SCALE * b[mask], RATIO_SCALE * b[mask] / a[mask])
                )
            else:
                for w in (1.0, -1.0):
                    rows.append(
                        (
                            np.column_stack((a[:, 1], w * b[:, 1])) + noise,
                            w * b,
                            w * b / a,
                        )
                    )
    if train:
        return inputs + noise, y
    return tuple(np.concatenate(t) for t in zip(*rows, strict=True))


def encode(obs, levels, request):
    x = np.empty((len(obs), 2, 3), dtype="f")
    x[:, :, 0] = obs
    x[:, :, 1] = [0.0, 1.0]
    x[:, :, 2] = [0.4, request]
    y = np.zeros((len(obs), 2, 6), dtype="f")
    y[:, 1] = levels
    return torch.from_numpy(x), torch.from_numpy(y)


class Shares(Task):
    @property
    def length(self):
        return 2

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        require(
            eval_size == 4 or (eval_size >= 16 and eval_size % 16 == 0),
            "Incomplete quartets",
        )
        n = max(1, eval_size // 16)
        s = seed if case_seed is None else case_seed
        base = population(s, n)
        x, d, r = base
        bank = {
            "id": encode(
                x, np.column_stack((SCALE * d[:, :3], RATIO_SCALE * r[:, :3])), 0.4
            )
        }
        for g in GROUPS:
            x, d, r = base if g in ("usual", "half", "double") else population(s, n, g)
            gain = {"half": 0.5, "double": 2.0}.get(g, 1.0)
            goal = np.column_stack(
                (gain * SCALE * d[:, [0, 1, 3, 3]], RATIO_SCALE * r[:, [3, 3]])
            )
            bank[g] = encode(gain * x, goal, 0.8)
        if train_size:
            x, y = population(seed, train_size, train=True)
            bank["train"] = encode(x, abs(y) if self.name == "share_folded" else y, 0.3)
        return bank


def project(values):
    a, b, c, r, s, t = values.split(1, dim=-1)
    return torch.cat(
        (a, b, b + 4 * (b - a), b + 16 * (b - c), s + 4 * (s - r), s + 16 * (s - t)), -1
    )


class Forecast(Predictor):
    def __init__(self, task, width, *, arm, geometry):
        require(geometry in GEOMETRIES, "Wrong geometry")
        super().__init__(
            task, width, arm=arm, mode="local" if geometry == "local" else "odd"
        )
        self.geometry = geometry
        self.folded = task.name == "share_folded"
        if self.dense:
            self.net[-1] = nn.Linear(self.net[-1].in_features, 6)

    def forward(self, x):
        v, seen, request = x.split(1, dim=-1)
        if self.geometry == "log":
            v = torch.asinh(v / NOISE) / 4
        elif self.geometry == "scaled":
            v = v * (1 + 19 * seen)
        else:
            v = v * 10

        def seq(signal):
            return torch.cat((signal, seen, torch.full_like(seen, 0.4)), -1)

        if self.folded:
            f = self.forecast(seq(torch.where(seen > 0, v.abs(), v)))
            y = torch.where(request < 0.35, f, f * v.sign())
        else:
            a, b = self.forecast(torch.cat((seq(v), seq(v * (1 - 2 * seen))), 0)).chunk(
                2, 0
            )
            y = (a - b) * 0.5
        return torch.where(request > 0.6, project(y), y) * seen


def summarize(raw, targets):
    p, y = (v["id"][:, 1, :].astype(float) for v in (raw, targets))

    def rms(a):
        return float(np.sqrt(np.mean(a * a)))

    def wrong(p, y):
        return 0.5 * (1 - np.sign(p) * np.sign(y))

    out = {
        "id": dict(
            rmse=rms(p[:, 1] - y[:, 1]) / SCALE,
            zero=rms(y[:, 1]) / SCALE,
            ratio30_error=wrong(p[:, 4], y[:, 4]).mean(),
            ratio_rmse=rms(p[:, 4] - y[:, 4]) / RATIO_SCALE,
            ratio_zero=rms(y[:, 4]) / RATIO_SCALE,
        )
    }
    for g in GROUPS:
        p, y = (v[g][:, 1, :].astype(float) for v in (raw, targets))
        nlaw = 3 if g in ("delay", "compound") else 4
        require(
            len(p) % (4 * nlaw) == 0
            and np.all(y != 0)
            and np.all(np.sign(y[:, 2:]) == np.sign(y[:, 2:3])),
            "Invalid matched panel",
        )
        short = wrong(p[:, 0], y[:, 0])
        d = out[g] = {"short": short.mean()}
        for j, rule in enumerate(RULES, 2):
            err = wrong(p[:, j], y[:, j])
            both = (1 - short) * (1 - err)
            flip, stable = 1 - both.reshape(nlaw, 2, 2, -1).mean((0, 2, 3))
            metrics = dict(
                error=err.mean(),
                either_flip=flip,
                either_stable=stable,
                regret=(err * abs(y[:, 2]) / SCALE).mean(),
                ties=np.mean(p[:, j] == 0),
            )
            d.update({rule + "_" + k: v for k, v in metrics.items()})
    return out


@contextmanager
def installed():
    tasks = {
        n: Shares(n, "paths", 3, 6, "shift", "ratio30_error", 0.4) for n in TASK_NAMES
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (3, 6) for n in tasks}),
        patch.dict(CLOCK, {n: 0.4 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
