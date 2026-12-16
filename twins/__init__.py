"""Increase the penalty on the contrast between matched calibration forecasts."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch

import contexts
from contexts import Context, KINDS, META, episodes
from harness import TASKS, runner
from harness.storage import require
from src.tasks import DIMS
from study.models import CLOCK

WEIGHTS = {"equal": 1, "four": 4, "sixteen": 16, "sixtyfour": 64, "rotate": 64}
NAMES = tuple(f"twin1192_{k}_{m}" for k in KINDS for m in WEIGHTS)


def terms(out, y, *, weight, rotate=False):
    require(
        out.shape == y.shape and out.ndim == 3 and len(out) % 2 == 0 and weight >= 1,
        "Need complete pairs",
    )
    err = out - y
    left, right = err[::2], err[1::2]
    if rotate:
        right = right.roll(1, 0)
    contrast = ((left - right) * 0.5).square()
    partner = contrast.roll(-1, 0) if rotate else contrast
    extra = torch.stack((contrast, partner), dim=1).flatten(0, 1)
    return ((err.square() + (weight - 1) * extra) * (2 / (1 + weight))).mean(-1)


class Twins(Context):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        data = super().batches(seed, eval_size, 0, case_seed=case_seed)
        if train_size:
            other = 20_000_000 + seed
            require(case_seed != other, "Overlapping validation and training")
            data["train"] = episodes(self.name.split("_")[1], other, train_size)["id"]
        return data


@contextmanager
def installed():
    tasks = {n: Twins(n, "paths", META + 3, 1, "longer", "rmse", 0.25) for n in NAMES}
    base = runner.train

    def train(model, task, *args, **kwargs):
        name = task.name.split("_")[-1]
        if name == "equal":
            return base(model, task, *args, **kwargs)
        loss = partial(terms, weight=WEIGHTS[name], rotate=name == "rotate")
        with patch.object(runner, "token_loss", loss):
            return base(model, task, *args, **kwargs)

    with (
        contexts.installed(),
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (5, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 0.25 for n in tasks}),
        patch.object(runner, "train", train),
    ):
        yield
