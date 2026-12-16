"""Train longer on either repeated or additional histories of the same system."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from harness import TASKS
from plants import simulate
import scheduling
from src.tasks import DIMS
from study.models import CLOCK

PREFIX = 768 * 32
STREAMS = ("retrain", "extend")


class Budget(scheduling.Schedule):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        bank = super().batches(
            seed, eval_size, min(train_size, PREFIX), case_seed=case_seed
        )
        if train_size <= PREFIX:
            return bank
        stream, law, view = self.name.split("_")
        first = bank["train"]
        if stream == "retrain":
            ix = torch.arange(train_size) % PREFIX
            bank["train"] = tuple(x[ix] for x in first)
        else:
            # Separate streams keep the smaller budget an exact prefix of the larger bank.
            u, m, dt = (np.random.default_rng([68318, seed, k]) for k in range(3))
            shape = (train_size - PREFIX, self.length)
            more = simulate(
                law,
                view,
                seed,
                u.uniform(-1, 1, shape).astype("f").astype(float),
                m.integers(0, 2, shape).astype(float),
                dt.uniform(0.175, 0.325, shape).astype("f").astype(float),
            )
            bank["train"] = tuple(
                torch.cat(pair) for pair in zip(first, more, strict=True)
            )
        return bank


@contextmanager
def installed():
    with scheduling.installed():
        tasks = {}
        for name, task in TASKS.items():
            for prefix in STREAMS:
                key = name.replace("schedule_", prefix + "_", 1)
                tasks[key] = Budget(**(vars(task) | dict(name=key)))
        with (
            patch.dict(TASKS, tasks, clear=True),
            patch.dict(
                DIMS, {k: (t.input_dim, t.output_dim) for k, t in tasks.items()}
            ),
            patch.dict(CLOCK, {k: t.dt_scale for k, t in tasks.items()}),
        ):
            yield
