"""Extended calibration study with two more laws, a third displacement and row-local reductions."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from harness import TASKS
import settings
from settings import D, FEATURES, SIZE, Setting, rate as original
from settings.models import Conditional, Forecast, model as base
from keyed.models import Retrieve
from routing import Projected

LAWS = (*settings.LAWS, "tilt", "notch")


def tilt(p, c, law=None, sign=1):
    return 1.15 + 0.29 * p + 0.13 * np.sin(3.8 * p) + c * (0.31 - 0.19 * p / (1 + p))


def notch(p, c, law=None, sign=1):
    return (
        1.23
        + 0.17 * p
        - 0.22 * np.exp(-(((p - 0.8) / 0.42) ** 2))
        + c * (0.22 + 0.09 * np.sin(3.7 * p))
        - sign * 0.31 * (c * c - D**2) / (1 + 0.4 * p)
    )


class Extra(Setting):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        name = self.name.removeprefix("conditional_")
        law = {"tilt": "slope", "notch": "open"}.get(name, name)
        rate = {"tilt": tilt, "notch": notch}.get(name, original)
        task = Setting("settings_" + law, "paths", FEATURES, 1, "joint", "terminal", 0.2)
        draw = seed if case_seed is None else case_seed
        with patch.object(settings, "rate", rate):
            bank = task.batches(seed, eval_size, train_size, case_seed=case_seed)
            x, c, _ = settings.histories(
                np.random.default_rng([308781, draw]), eval_size, "outside"
            )
            assert torch.equal(torch.from_numpy(x), bank["outside"][0])
            rng = np.random.default_rng([308797, draw])
            x[:, -1, SIZE + 1] = rng.choice([-1.0, 1.0], eval_size) * rng.uniform(
                0.12, 0.28, eval_size
            )
            x[:, -1, -1] = rng.uniform(0.3, 0.6, eval_size)
            for label, split in (("third", "joint"), ("third_mild", "mild")):
                a = np.concatenate((x, bank[split][0][:, -1:].numpy()), 1)
                y = settings.simulate(a, c, law)
                bank[label] = torch.from_numpy(a), torch.from_numpy(y.astype(np.float32)[..., None])
        return bank


@contextmanager
def installed():
    tasks = {
        "conditional_" + k: Extra(
            "conditional_" + k, "paths", FEATURES, 1, "joint", "terminal", 0.2
        )
        for k in LAWS
    }
    with settings.installed(), patch.dict(TASKS, tasks, clear=True):
        yield


class Basis(Conditional):
    """A separate reduction per frequency coefficient avoids GEMM accumulation by row index."""

    def rate(self, p, c):
        b = torch.exp(-((p - self.knots) / 0.27).square())
        rows = self.linear[:, 0] + p * self.linear[:, 1] + (b[..., None, :] * self.extra).sum(-1)
        w = rows[..., 0:1]
        if len(self.linear) >= 2:
            w = w + c * rows[..., 1:2]
        if len(self.linear) == 3:
            w = w + c.square() * rows[..., 2:3]
        return 1.1 + 0.35 * p + 2 * w


def model(task, width, *, kind, rule="energy", soft=False):
    if not isinstance(task, Setting):
        raise ValueError("Expected a calibration task")
    if kind in ("pooled", "basis", "quadratic"):
        return Forecast((Retrieve if soft else Projected)(Basis(kind, rule)))
    return base(task, width, kind=kind, rule=rule, soft=soft)
