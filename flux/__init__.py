"""Can a Transformer follow recorded B–H loops when samples get farther apart?"""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from extension import paths
from harness import TASKS
from harness.storage import require
from harness.tasks import Task
from src.tasks import DIMS
from study.models import CLOCK
from .cells import CHANNELS, Forecast as Forecast
from .data import (
    AHEAD,
    BANDS,
    FEATURES,
    RATIO,
    SOURCE,
    encode,
    ordinary,
    read,
    returns,
    scales,
)

NAMES = {f"flux_{band}_{m.lower()}": (band, m) for m in SOURCE for band in BANDS}


class Flux(Task):
    @property
    def length(self):
        return AHEAD

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        require(case_seed is None and eval_size in (4, 256), "Use fixed trajectories")
        band, material = NAMES[self.name]
        data = read(material)
        normal = scales(data, band)
        bank = {}
        for part, w in (("coarse", ordinary(data, "dense")), ("loop", returns(data))):
            for key in (None, "linear", "measured"):
                bank[part if key is None else part + "_" + key] = encode(
                    data,
                    w,
                    normal,
                    coarse=True,
                    loop=part == "loop",
                    refine=key,
                    limit=eval_size,
                )
            x, y = bank[part]
            changed = x.copy()
            changed[..., -1] /= RATIO
            bank[part + "_short"] = changed, y
        if band == "dense":
            bank["id"] = tuple(v[:, :AHEAD] for v in bank["coarse_measured"])
        else:
            bank["id"] = encode(data, ordinary(data, "fast"), normal, limit=eval_size)
        if train_size:
            bank["train"] = encode(
                data, ordinary(data, band, seed=seed, size=train_size), normal
            )
        return {
            k: (torch.from_numpy(x), torch.from_numpy(y)) for k, (x, y) in bank.items()
        }


def assess(pred, truth):
    require(
        pred.shape == truth.shape and truth.shape[1:] == (AHEAD, 1), "Bad endpoints"
    )
    y = truth[:, :, 0].astype(float)
    p = pred[:, :, 0].astype(float)
    error = p - y
    last = error[:, -1]
    direction = np.sign(y[:, -1]) * np.sign(p[:, -1])

    def rms(v):
        return float(np.sqrt((v * v).mean()))

    return dict(
        rmse=rms(error),
        zero=rms(y),
        terminal=rms(last),
        persistence=rms(y[:, -1]),
        mae=float(np.mean(abs(last))),
        wrong=float(np.mean((1 - direction) / 2)),
    )


def summary(raw, truth):
    out = {}
    for k, v in truth.items():
        base = k.split("_")[0]
        stride = RATIO if k.endswith(("_linear", "_measured")) else 1
        require(
            np.array_equal(v[:, stride - 1 :: stride], truth[base]), "Mismatched labels"
        )
        out[k] = assess(raw[k][:, stride - 1 :: stride], truth[base])
    return out


@contextmanager
def installed():
    tasks = {n: Flux(n, "paths", FEATURES, 1, "coarse", "rmse", 1.0) for n in NAMES}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (CHANNELS, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 1.0 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summary),
    ):
        yield
