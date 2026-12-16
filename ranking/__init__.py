"""Forecast the 2.5x checkpoint on new configurations and new datasets."""

from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from extension import paths
from harness import TASKS
from harness.storage import require
from harness.tasks import Task
from scripts.learning_data import DATASETS, RUNS
from src.tasks import DIMS
from study.models import CLOCK, Hybrid
from study.run import file_hash

PREFIX = "1932aacca18e8f13ee2dc99e48cc472d1f3806b547ab9bfbe1f831a5b5324115"
NAMES = ("ranking_left", "ranking_right")
FOLDS = np.split(np.random.default_rng(967501).permutation(DATASETS), [17])
TRAIN, DEV, TEST = np.split(
    np.random.default_rng(967502).permutation(RUNS), [800, 1000]
)
STUDIES = {"ranking_a": range(129233, 129249), "ranking_b": range(130228, 130244)}
ARMS = (
    "swiglu",
    "liquid",
    "liquid_const",
    "affine",
    "gru",
    "cfc",
    "delta",
    "liquid_both",
    "standalone_gru",
    "mlp",
)
CLOCKS = ("real", "short")


def read_prefix(path):
    require(
        path.stat().st_size == DATASETS * RUNS * 20 * 8 and file_hash(path) == PREFIX,
        "Wrong LCBench prefix",
    )
    return np.fromfile(path, "<f8").reshape(DATASETS, RUNS, 20)


def checkpoints(curves, d):
    """Inputs at four multiples of d, using original percentage points."""
    d = np.broadcast_to(d, (len(curves),))
    require(
        curves.shape == (len(d), 20) and np.isin(d, (1, 2, 5)).all(),
        "Unexpected observations",
    )
    ix = d[:, None] * np.arange(1, 5)
    x = np.take_along_axis(curves, ix - 1, axis=1)
    if np.all(d == 5):
        # Only the distance from the latest observation is available before opening epoch 50.
        return x, x
    require((d <= 2).all(), "Cannot mix decisions into fitting")
    lo, half = np.divmod(5 * ix, 2)
    y = (
        np.take_along_axis(curves, lo - 1, axis=1)
        + np.take_along_axis(curves, lo + half - 1, axis=1)
    ) / 2
    return x, y


def encode(values, y, d):
    changes = np.diff(values, axis=1, prepend=values[:, :1])
    x = np.stack(
        (
            values / 50 - 1,
            changes / 10,
            np.broadcast_to(np.asarray(d).reshape(-1, 1) / 10, values.shape),
        ),
        axis=-1,
    )
    return torch.from_numpy(x.astype("f")), torch.from_numpy(
        (y[..., None] / 10).astype("f")
    )


class Ranking(Task):
    @property
    def length(self):
        return 4

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        require(case_seed is None and eval_size in (4, len(TEST)), "Use fixed split")
        a = read_prefix(Path(os.environ["RANKING_FILE"]))
        k = NAMES.index(self.name)
        fit, held = FOLDS[k], FOLDS[1 - k]

        def grid(rows, cols):
            panel = a[np.ix_(rows, cols)].reshape(-1, 20)
            return panel[:4] if eval_size == 4 else panel

        bank = {"id": encode(*checkpoints(grid(fit, DEV), 2), 2)}
        decisions = checkpoints(grid(held, TEST), 5)
        bank["real"] = encode(*decisions, 5)
        bank["short"] = encode(*decisions, 2)
        if train_size:
            rng = np.random.default_rng([967504, k, seed])
            curves = a[rng.choice(fit, train_size), rng.choice(TRAIN, train_size)]
            d = rng.integers(1, 3, train_size)
            bank["train"] = encode(*checkpoints(curves, d), d)
        return bank


def summary(raw, truth):
    y = 10 * truth["id"][:, -1].astype(float)
    diffs = {k: 10 * (raw[k][:, -1].astype(float) - t[:, -1]) for k, t in truth.items()}
    scores = {
        "id": dict(rmse=np.sqrt(np.mean(diffs["id"] ** 2)), zero=np.sqrt(np.mean(y**2)))
    }
    for k in CLOCKS:
        scores[k] = dict(
            mean_change=diffs[k].mean(), rms_change=np.sqrt(np.mean(diffs[k] ** 2))
        )
    return scores


@contextmanager
def installed():
    tasks = {n: Ranking(n, "paths", 3, 1, "id", "rmse", 0.2) for n in NAMES}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (3, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 0.2 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summary),
    ):
        yield


class Predictor(nn.Module):
    def __init__(self, task, width, *, arm, scaled):
        super().__init__()
        require(arm in ARMS and isinstance(scaled, bool), "Unknown ranking method")
        self.scaled = scaled
        self.arm = arm
        if arm == "standalone_gru":
            h = round(2.5625 * width)
            self.net = nn.GRU(3, h, batch_first=True)
            self.head = nn.Linear(h, 1)
        elif arm == "mlp":
            h = round(4.34375 * width)
            self.net = nn.Sequential(
                nn.Linear(12, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1)
            )
        else:
            self.net = Hybrid(
                task.name,
                arm.removesuffix("_both"),
                width,
                placement="both" if arm.endswith("_both") else "last",
            )
            self.net.regression = False

    def forward(self, x):
        if self.arm == "mlp":
            prior = nn.functional.pad(x, (0, 0, 3, 0)).unfold(1, 4, 1)
            change = self.net(prior.flatten(2))
        elif self.arm == "standalone_gru":
            change = self.head(self.net(x)[0])
        else:
            change = self.net(x)
        if self.scaled:
            change = change * (0.1 + x[..., 1:2].abs())
        return 5 * (1 + x[..., :1]) + change
