"""Counterfactual calibration histories for a single forecaster on many systems."""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import torch
from torch import nn

from extension import paths
from harness import TASKS, build_model
from harness.tasks import Task
from plants import advance
from src.tasks import DIMS
from study.models import CLOCK

COUNT = 12
META = COUNT * 4
KINDS = ("exchange", "valve", "lag", "direct")
NOISE = 0.005


def response(kind, u, m, dt, a, b, reverse):
    """New path from rest. The mode bit's meaning depends on the system."""
    if kind not in KINDS:
        raise ValueError(kind)
    y = z = np.zeros_like(a, dtype=float)
    result = []
    for drive, mode, step in zip(u.T, m.T, dt.T, strict=True):
        effective = np.abs(mode - reverse)
        if kind == "exchange":
            y, z = advance(kind, y, z, drive, effective, step, a, b)
        else:
            rate = a * (0.35 + 1.3 * effective)
            y, z = advance(
                "lag" if kind == "direct" else kind, y, z, drive, 0, step, rate, b
            )
        result.append(z if kind == "direct" else y)
    return np.stack(result, 1)


def episodes(kind, seed, n, train=False):
    if n < 2 or n % 2:
        raise ValueError("Supply complete pairs")
    rng = np.random.default_rng([69601 if train else 69602, seed])
    count = n if train else n // 2

    def repeat(x):
        return x if train else x.repeat(2, 0)

    a = repeat(rng.uniform(1.3, 3.2, count))
    b = repeat(rng.uniform(1.1, 2.9, count))
    reverse = repeat(rng.integers(0, 2, count))
    if not train:
        reverse[1::2] = 1 - reverse[1::2]

    def commands():
        u = repeat(rng.uniform(-1, 1, (count, COUNT)).astype("f").astype(float))
        m = repeat(rng.integers(0, 2, (count, COUNT)))
        return u, m, repeat(rng.random((count, COUNT)))

    cu, cm, p = commands()
    ct = (0.175 + 0.15 * p).astype("f").astype(float)
    measured = response(kind, cu, cm, ct, a, b, reverse) + repeat(
        rng.normal(0, NOISE, (count, COUNT))
    )
    context = np.stack((cu, cm, measured, ct), -1).reshape(n, META)
    u, m, p = commands()

    def pack(dt, folds=1):
        inputs = u.repeat(folds, 1), m.repeat(folds, 1), dt.astype("f").astype(float)
        target = response(kind, *inputs, a, b, reverse)
        x = np.zeros((*target.shape, META + 3), dtype="f")
        x[:, 0, :META] = context
        x[..., META:] = np.stack(inputs, -1)
        return torch.from_numpy(x), torch.from_numpy(target[..., None].astype("f"))

    ordinary = pack(0.175 + 0.15 * p)
    if train:
        return ordinary
    dt = (0.56 + 0.08 * p).astype("f").astype(float)
    result = {"id": ordinary, "mild": pack(0.41 + 0.08 * p), "longer": pack(dt)}
    for key, part in (
        ("equal", dt / 2),
        ("uneven", dt * repeat(rng.choice([0.125, 0.875], (count, COUNT)))),
    ):
        x, y = pack(np.stack([part, dt - part], 2).reshape(n, -1), 2)
        torch.testing.assert_close(
            y[:, 1::2], result["longer"][1], atol=3e-7, rtol=2e-6
        )
        result[key] = (x, y)
    return result


class Context(Task):
    @property
    def length(self):
        return COUNT

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        kind = self.name.split("_")[1]
        data = episodes(kind, seed if case_seed is None else case_seed, eval_size)
        if train_size:
            data["train"] = episodes(kind, seed, train_size, True)
        return data


def score(raw, truth):
    yhat, y = [v.astype(float) for v in (raw, truth)]
    if len(y) % 2 or y.shape[1] not in (COUNT, 2 * COUNT):
        raise ValueError("Broken twins")
    if y.shape[1] == 2 * COUNT:
        yhat, y = yhat[:, 1::2], y[:, 1::2]
    p, q = yhat[::2], yhat[1::2]
    a, b = y[::2], y[1::2]

    def rms(x):
        return float(np.sqrt(np.mean(x * x)))

    midpoint = rms((p + q - a - b) / 2)
    difference = rms((p - q - a + b) / 2)
    rmse = rms(yhat - y)
    if not np.isclose(rmse**2, midpoint**2 + difference**2, rtol=1e-10, atol=1e-14):
        raise ValueError("Broken error decomposition")
    return dict(
        rmse=rmse,
        zero=rms(y),
        floor=rms((a - b) / 2),
        common=midpoint,
        difference=difference,
        swapped=rms(yhat - y.reshape(-1, 2, *y.shape[1:])[:, ::-1].reshape(y.shape)),
        terminal=rms(yhat[:, -1] - y[:, -1]),
    )


@contextmanager
def installed():
    tasks = {
        "context_" + k: Context(
            "context_" + k, "paths", META + 3, 1, "longer", "rmse", 0.25
        )
        for k in KINDS
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (5, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 0.25 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(
            paths, "summarize", lambda raw, y: {k: score(raw[k], y[k]) for k in y}
        ),
    ):
        yield


class Prompt(nn.Module):
    def __init__(self, task, width, *, spec, blind=False):
        super().__init__()
        self.net = build_model(replace(task, family="core", input_dim=5), spec, width)
        if not getattr(self.net, "regression", False):
            raise TypeError("Expected residual trunk")
        self.net.regression = False
        self.blind = blind

    def forward(self, x):
        past = x[:, 0, :META].reshape(len(x), COUNT, 4)
        r = past[..., 2:3]
        history = torch.cat(
            (
                past[..., :2],
                torch.zeros_like(r) if self.blind else r,
                torch.ones_like(r),
                past[..., 3:],
            ),
            -1,
        )
        current = x[..., META:]
        query = torch.cat(
            (current[..., :2], torch.zeros_like(current[..., :2]), current[..., 2:]), -1
        )
        return self.net(torch.cat((history, query), 1))[:, COUNT:]
