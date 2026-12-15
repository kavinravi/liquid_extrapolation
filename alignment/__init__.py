"""Same positional command distributions, different temporal order and new physical responses."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from exposure import H, MeanTask
from harness import TASKS
from observedfit.__main__ import installed as objectives
from reversals import FIELDS, arrange, observations


POLICIES = ("uniform", "hold", "reverse")


class Jump(MeanTask):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        _, law, policy = self.name.split("_")
        rng = np.random.default_rng([1_877_000_001, seed if case_seed is None else case_seed])
        data = {}

        def add(name, u, h=H):
            x = np.ones((*u.shape, 3), np.float32)
            x[..., 0], x[..., 2] = u, h
            y = observations(x, law)
            data[name] = (torch.from_numpy(x[..., ::2].copy()), torch.from_numpy(y[..., None]))

        if train_size:
            stream = np.random.default_rng([1_877_000_000, seed])
            u = stream.uniform(-1, 1, (train_size, 24)).astype(np.float32)
            add("train", arrange(u, policy, seed))
        add("id", rng.uniform(-1, 1, (eval_size, 24)))
        add("four", rng.uniform(-1, 1, (eval_size, 96)), H / 4)
        sign = np.where(np.arange(eval_size)[:, None] % 2, -1, 1)
        jump = sign * rng.uniform(0.9, 1, (eval_size, 2))
        u = np.column_stack((-jump[:, 0].repeat(32).reshape(-1, 32), jump[:, 1]))
        add("jump", u)
        add("short", u[:, -17:])
        add("inner", 0.75 * u)
        add("vary", np.column_stack((-sign * rng.uniform(0.8, 1, (eval_size, 32)), jump[:, 1])))
        add("faster", u, np.r_[np.full(32, H), H / 4])
        return data


@contextmanager
def installed():
    worlds = {}
    for law in FIELDS:
        for policy in POLICIES:
            key = f"align_{law}_{policy}"
            worlds[key] = Jump(key, "paths", 2, 1, "jump", "terminal", H)
    with objectives(), patch.dict(TASKS, worlds, clear=True):
        yield
