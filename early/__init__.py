"""Anticipate a future reversal after observing only pre-crossing responses."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from extension import paths
from harness import TASKS
from harness.storage import require
from harness.tasks import Task
from scripts.crossover import H, LAWS, NOISE, ORDERS, branch
from src.tasks import DIMS
from study.models import CLOCK, Hybrid

TIMES = dict(short=0.30, id=0.40, long=0.80, far=1.6)
TRAIN = np.array([0.25, 0.30, 0.35, 0.375, 0.40, 0.40, 0.40, 0.40])
SCALE = 20.0
WIDTH = 0.025
SLOPE = 0.10
GROUPS = ("", "half_", "double_", "shift_")


def population(seed, n, train=False, shift=False, validation=False):
    """Independent simulated settings, balanced test panels and exact measurement matches."""
    require(n > 0 and not (train and shift), "Invalid group")
    rng = np.random.default_rng([959203 if train else 959204 + int(shift), seed])
    ranges = (
        ((0.8, 1.1), (4.6, 5.4), (0.57, 0.67))
        if shift
        else ((1.1, 2), (2.8, 4.6), (0.43, 0.57))
    )
    params = tuple(rng.uniform(a, b, n) for a, b in ranges) + (rng.normal(size=(n, 2)),)
    signs = rng.choice([-1.0, 1.0], n) if train else None
    kind = rng.integers(0, 8, n) if train else None
    sampled = rng.integers(0, len(TRAIN), n) if train else None
    times = (
        TRAIN if train else np.array(list(TIMES.values())[: 2 if validation else None])
    )
    query = np.r_[H, H - WIDTH, 2 * H, times, times - WIDTH]
    result = []
    for j, law in enumerate(LAWS):
        first = None
        for i, order in enumerate(ORDERS):
            ix = np.flatnonzero(kind == 2 * j + i) if train else slice(None)
            part = tuple(u[ix] for u in params)
            a, b = branch(law, part, order, query)
            d = a - b
            y = np.column_stack((d[:, 0], d[:, 2] - d[:, 0]))
            if not train:
                k = 2 if law == "transport" else 1
                if i:
                    np.testing.assert_allclose(y[:, :k], first, atol=1e-14, rtol=0)
                    y[:, :k] = first
                else:
                    first = y[:, :k].copy()
            early = np.column_stack([d[:, 0], (d[:, 0] - d[:, 1]) * (SLOPE / WIDTH)])
            z = d[:, 3 : 3 + len(times)]
            response = np.stack([z, (z - d[:, 3 + len(times) :]) * (SLOPE / WIDTH)], -1)
            if train:
                require((z > 0).all(), "Training crossed the reversal")
                response = response[np.arange(len(z)), sampled[ix]]
                result.append((ix, y, early, response))
            else:
                for sign in (1.0, -1.0):
                    result.append(
                        (sign * y + NOISE * part[-1], sign * early, sign * response)
                    )
    if train:

        def join(index):
            out = np.empty((n, 2))
            for row in result:
                out[row[0]] = row[index]
            return out * signs[:, None]

        return join(1) + NOISE * params[-1], join(2), join(3), times[sampled]
    return tuple(np.concatenate(col) for col in zip(*result, strict=True))


def encode(readings, early, final, t, scale=1.0):
    x = np.empty((len(readings), 2, 3), dtype="f")
    x[:, :, 0] = readings * (scale * SCALE)
    x[:, :, 1] = [0, 1]
    x[:, 0, 2] = H
    x[:, 1, 2] = t - H
    y = np.stack([early, final], 1) * (scale * SCALE)
    return torch.from_numpy(x), torch.from_numpy(y.astype("f"))


class Early(Task):
    @property
    def length(self):
        return 2

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        require(
            eval_size == 4 or (eval_size > 0 and eval_size % 16 == 0),
            "Need complete matched sets",
        )
        key = seed if case_seed is None else case_seed
        n = max(1, eval_size // 16)
        full = self.name == "early_test"
        base = population(key, n, validation=not full)
        bank = {}
        for group in GROUPS if full else ("",):
            x, y, z = population(key, n, shift=True) if group == "shift_" else base
            scale = {"half_": 0.5, "double_": 2.0}.get(group, 1.0)
            for i, (name, t) in enumerate(TIMES.items()):
                if (not full and t > 2 * H) or (group and name not in ("id", "long")):
                    continue
                bank[group + name] = encode(x, y, z[:, i], t, scale)
        if train_size:
            bank["train"] = encode(*population(seed, train_size, train=True))
        return bank


def wrong(prediction, target):
    signs = np.sign(prediction[:, -1, 0]) * np.sign(target[:, -1, 0])
    return 0.5 * (1 - signs.astype(float))


def score(prediction, target):
    p = prediction[:, -1].astype(float) / SCALE
    y = target[:, -1].astype(float) / SCALE
    require(len(p) % 16 == 0 and np.all(y[:, 0] != 0), "Incomplete matched panel")
    miss = wrong(prediction, target)
    by = miss.reshape(4, 2, 2, -1)
    rmse = np.sqrt(np.mean((p - y) ** 2, axis=0))
    return dict(
        rmse=rmse[0],
        velocity=rmse[1] / SLOPE,
        zero=np.sqrt(np.mean(y[:, 0] ** 2)),
        joint=np.sqrt(np.mean((p - y) ** 2)),
        error=miss.mean(),
        ties=np.mean(p[:, 0] == 0),
        regret=(miss * np.abs(y[:, 0])).mean(),
        **{name: by[i].mean() for i, name in enumerate(LAWS)},
        **{name: by[:, i].mean() for i, name in enumerate(ORDERS)},
    )


def summary(raw, truth):
    scores = {k: score(raw[k], y) for k, y in truth.items()}
    if "long" in truth:
        short = wrong(raw["short"], truth["short"])
        for group in GROUPS:
            for name in ("long", "far"):
                if group + name not in truth:
                    continue
                last = raw[group + "id"].astype(float)
                projected = last.copy()
                projected[:, -1, 0] += (TIMES[name] - 2 * H) / SLOPE * last[:, -1, 1]
                s = score(projected, truth[group + name])
                # The early slope is used only to predict a later level.
                del s["velocity"], s["joint"]
                scores[group + "project_" + name] = s
                if not group:
                    for k, p in ((name, raw[name]), ("project_" + name, projected)):
                        later = wrong(p, truth[name])
                        either = 1 - (1 - short) * (1 - later)
                        flip, stable = either.reshape(4, 2, 2, -1).mean((0, 2, 3))
                        scores[k].update(
                            either=either.mean(),
                            either_flip=flip,
                            either_stable=stable,
                            order=(later + short - 2 * short * later).mean(),
                        )
    return scores


@contextmanager
def installed():
    tasks = {
        name: Early(name, "paths", 3, 2, primary, "rmse", H)
        for name, primary in (("early_dev", "id"), ("early_test", "long"))
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {name: (3, 2) for name in tasks}),
        patch.dict(CLOCK, {name: H for name in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summary),
    ):
        yield


class Predictor(nn.Module):
    def __init__(self, task, width, *, arm, odd=False):
        super().__init__()
        self.odd = odd
        self.dense = arm == "mlp"
        if self.dense:
            d = round(4.5 * width)
            self.net = nn.Sequential(
                nn.Linear(4, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2)
            )
        else:
            self.net = Hybrid(task.name, arm, width)
            self.net.regression = False

    def forward(self, x):
        if self.odd:
            x = torch.cat((x, torch.cat((-x[..., :1], x[..., 1:]), -1)), 0)
        if self.dense:
            prior = torch.cat((torch.zeros_like(x[:, :1, :1]), x[:, :-1, :1]), 1)
            x = torch.cat((x, prior), -1)
        y = self.net(x)
        if self.odd:
            a, b = y.chunk(2, 0)
            y = (a - b) * 0.5
        return y
