"""Voltage changes across four commanded holds after twelve readings."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from contexts import COUNT, META
from extension import paths
from harness import TASKS
from harness.tasks import Task
from src.tasks import DIMS
from study.models import CLOCK
from .record import records

PART = dict(
    id="id", ordinary="ordinary", coarse="ordinary", novel="novel", divided="novel"
)


def windows(u, novel):
    if novel:
        edges = np.r_[1 + np.flatnonzero(u[1:-1] != u[2:]), 120]
    else:
        edges = np.arange(4, 121, 4)
        if (np.diff(u[1:].reshape(-1, 4), axis=1) != 0).any():
            raise ValueError("Current changed inside a training slot")
    cuts = np.lib.stride_tricks.sliding_window_view(edges[edges >= COUNT], 5)
    if len(cuts) < 4 or (np.diff(cuts, axis=1) < 2).any():
        raise ValueError("Too few complete holds")
    return cuts[(2 * np.arange(4) + 1) * len(cuts) // 8]


def encode(templates, traces, code, times, *, divide=False, rng=None):
    if (
        times.shape != (len(traces), 5)
        or (times[:, 0] < COUNT).any()
        or (times[:, -1] > 120).any()
    ):
        raise ValueError("Invalid forecast times")
    start, end = times[:, :1], times[:, 1:]
    dt = np.diff(times, axis=1)
    if (dt < 2).any():
        raise ValueError("Cannot halve this hold")
    if divide:
        offset = dt // 2 if rng is None else rng.integers(1, dt)
        end = np.stack((end - dt + offset, end), 2).reshape(len(code), -1)
        dt = np.diff(end, axis=1, prepend=start)
    row = np.arange(len(code))[:, None]
    initial = traces[row, start]
    hist = start + np.arange(1 - COUNT, 1)
    history = np.stack(
        (
            templates[code[:, None], hist],
            np.broadcast_to(initial - 3.5, hist.shape),
            10 * (traces[row, hist] - initial),
            np.full(hist.shape, 1 / 8),
        ),
        -1,
    )
    x = np.zeros((*end.shape, META + 3), dtype="f")
    x[:, 0, :META] = history.reshape(len(code), META)
    x[..., META] = templates[code[:, None], end]
    x[..., META + 1] = initial - 3.5
    x[..., META + 2] = dt / 8
    y = 10 * (traces[row, end] - initial)
    return torch.from_numpy(x), torch.from_numpy(y[..., None].astype("f"))


def training(templates, data, seed, n):
    rng = np.random.default_rng([69691, seed])
    _, code, traces = data
    idx = rng.integers(0, len(code), n)
    start = rng.integers(3, 27, (n, 1)) * 4
    times = start + 4 * np.arange(5)
    return encode(templates, traces[idx], code[idx], times, divide=True, rng=rng)


def examples(templates, data, key, limit=None):
    _, code, traces = data
    novel = PART[key] == "novel"
    indices = range(4, 8) if novel else range(4)
    times = np.stack([windows(templates[i], novel) for i in indices])
    if not np.isin(code, list(indices)).all():
        raise ValueError("Crossed pulse families")
    if limit is not None and limit != 4 and limit < 4 * len(code):
        raise ValueError("Require full evaluation bank")
    rows = np.repeat(np.arange(len(code)), 4)[:limit]
    cuts = times[code - indices.start].reshape(-1, 5)[:limit]
    return encode(
        templates,
        traces[rows],
        code[rows],
        cuts,
        divide=key in ("id", "ordinary", "divided"),
    )


class Pulse(Task):
    @property
    def length(self):
        return 8

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        templates, groups = records()
        grids = ("id",) if self.name.endswith("_cal") else PART
        bank = {k: examples(templates, groups[PART[k]], k, eval_size) for k in grids}
        if train_size:
            bank["train"] = training(templates, groups["train"], seed, train_size)
        return bank


def scores(pred, truth, cells):
    """Mean of within-cell endpoint RMSEs in millivolts."""
    if (
        pred.shape != truth.shape
        or len(truth) != len(cells)
        or truth.shape[1:] not in ((8, 1), (4, 1))
    ):
        raise ValueError("Invalid pulse predictions")
    stride = truth.shape[1] // 4
    target = truth[:, stride - 1 :: stride, 0].astype(float) * 100
    err = pred[:, stride - 1 :: stride, 0].astype(float) * 100 - target
    _, idx, counts = np.unique(cells, return_inverse=True, return_counts=True)

    def rms_by_cell(square):
        return np.sqrt(np.bincount(idx, weights=square) / counts)

    values = rms_by_cell((err**2).mean(1))
    return dict(
        rmse=values.mean(),
        zero=rms_by_cell((target**2).mean(1)).mean(),
        pooled=np.sqrt((err**2).mean()),
        persistence=np.sqrt((target**2).mean()),
        terminal=rms_by_cell(err[:, -1] ** 2).mean(),
        **{f"cell{i:02d}": v for i, v in enumerate(values)},
    )


def summary(raw, truth):
    _, groups = records()
    result = {}
    for k, y in truth.items():
        cells = np.repeat(groups[PART[k]][0], 4)
        if len(y) not in (4, len(cells)):
            raise ValueError("Incomplete evaluation")
        result[k] = scores(raw[k], y, cells[: len(y)])
    for a, b in (("ordinary", "coarse"), ("divided", "novel")):
        if a in truth and not np.array_equal(truth[a][:, 1::2], truth[b]):
            raise ValueError("Unmatched pulse endpoints")
    return result


@contextmanager
def installed():
    tasks = {
        k: Pulse(k, "paths", META + 3, 1, primary, "rmse", 0.25)
        for k, primary in (("pulse_transfer", "novel"), ("pulse_cal", "id"))
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (5, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 0.25 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summary),
    ):
        yield
