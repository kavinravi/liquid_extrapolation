"""Windowed Silverbox development fits. Only the published training region is eligible."""

import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from scipy.io import loadmat

from extension import measured
from extension.flow import STEP
from harness import TASKS, Task, evaluation
from harness.__main__ import main
from study.run import file_hash

SHA = "2398dda503ac4c30f46c7a1ba09d8a8864d001cc71bbeb59f207a054cc592d8c"
TRAIN = slice(40650, 105712)
STARTS = (40986, 49678, 58370, 67062, 75754, 84446)
HOLDOUT = {"id": 93138, "next": 101830}
PERIOD = 8192
WINDOW = measured.WINDOW
Y_SCALE = 0.055


def archive(path):
    if file_hash(Path(path)) != SHA:
        raise ValueError("Unexpected Silverbox archive")
    with ZipFile(path) as z:
        data = loadmat(z.open("SilverboxFiles/SNLS80mV.mat"), variable_names=["V1", "V2"])
    return np.stack([data[k][0] for k in ("V1", "V2")], axis=-1)


@lru_cache(maxsize=1)
def training(path):
    return torch.from_numpy(archive(path)[TRAIN].copy())


def encode(pair):
    stim = (pair[..., 0:1] - 0.006) / 0.022
    return torch.cat((stim, torch.full_like(stim, STEP)), -1).float(), (
        pair[..., 1:2] / Y_SCALE
    ).float()


def windows(train, seed, train_size, eval_size):
    starts = PERIOD - WINDOW + 1
    if train.shape != (TRAIN.stop - TRAIN.start, 2) or not torch.isfinite(train).all():
        raise ValueError("Expected just the official estimation segment")
    if not 0 <= train_size <= len(STARTS) * starts or eval_size % 4 or not 4 <= eval_size <= 60:
        raise ValueError("Outside available development windows")
    bank = {}
    if train_size:
        g = torch.Generator().manual_seed(417_000_000 + seed)
        idx = torch.randperm(len(STARTS) * starts, generator=g)[:train_size]
        base = torch.tensor(STARTS)[idx // starts] + idx % starts - TRAIN.start
        bank["train"] = encode(train[base[:, None] + torch.arange(WINDOW)])
    for split, begin in HOLDOUT.items():
        record = train.narrow(0, begin - TRAIN.start, eval_size * WINDOW)
        bank[split] = encode(record.view(eval_size, WINDOW, 2))
    return bank


@dataclass(frozen=True)
class SilverTask(Task):
    archive_sha256: str = SHA

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if not os.getenv("SILVERBOX_ZIP"):
            raise ValueError("Set SILVERBOX_ZIP to the public SilverboxFiles.zip")
        return windows(training(os.environ["SILVERBOX_ZIP"]), seed, train_size, eval_size)


TASK = SilverTask("silverbox_dev", "measured", 2, 1, "next", "rmse")


def summarize(predictions, targets):
    result = measured.summarize(predictions, targets)
    for row in result.values():
        for i in range(4):
            row[f"quarter_{i + 1}"] = row.pop(f"phase_{i + 16}")
        row["volts"] = row["rmse"] * Y_SCALE
    return result


@contextmanager
def installed():
    # The released measurement scorer names four blocks by circuit phase. These are time quarters.
    scorer = SimpleNamespace(WARM=measured.WARM, summarize=summarize)
    with (
        patch.dict(TASKS, {TASK.name: TASK}, clear=True),
        patch.object(evaluation, "measured", scorer),
    ):
        yield


if __name__ == "__main__":
    with installed():
        raise SystemExit(main())
