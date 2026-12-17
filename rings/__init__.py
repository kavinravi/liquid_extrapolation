"""Held-out operating conditions using the same feedforward grafts as the reversal test."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from harness import TASKS
from harness.storage import require
from harness.tasks import Task
from extension import paths
from src.tasks import DIMS
from study.models import CLOCK
from stiction import Predictor, Local
from .data import (
    LENGTH,
    TASK_NAMES,
    groups,
    records,
    sequence,
    summarize,
    testing,
    training,
)


class Ring(Task):
    @property
    def length(self):
        return LENGTH

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        require(case_seed is None and eval_size in (4, 128), "Fixed ring test cases")
        data = records()
        bank = {}
        for k, ids in groups().items():
            if k == "train":
                if not train_size:
                    continue
                sample = training(ids, train_size, seed)
            else:
                sample = testing(ids, eval_size)
            x, y = sequence(data, *sample, self.name)
            bank[k] = torch.from_numpy(x), torch.from_numpy(y)
        return bank


@contextmanager
def installed():
    tasks = {n: Ring(n, "paths", 3, 1, "slow", "rmse", 0.25) for n in TASK_NAMES}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (5, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 0.25 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


def model(task, width, *, local=False, **kwargs):
    return (Local if local else Predictor)(task, width, **kwargs)
