"""Train the unchanged calibration forecaster on a gradually changing representation."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

import contexts
from contexts import COUNT, KINDS, META, Context, episodes
from harness import TASKS
from src.tasks import DIMS
from study.models import CLOCK

BATCH = 32
STEPS = 2048
METHODS = ("lead", "inputs", "targets", "gain", "shuffle")
SOURCES = ("source", "abrupt", "random")
NAMES = tuple(
    f"course912_{kind}_{method}"
    for kind in KINDS
    for method in METHODS + (() if kind == "direct" else SOURCES)
)


def emphasize(v, dt, alpha):
    """Add a backward difference. Both paths start from rest."""
    change = torch.diff(v, dim=1, prepend=torch.zeros_like(v[:, :1]))
    return v + (0.5 * alpha) * change / dt


def prepare(x, y, method, seed):
    """Modify only the training bank. Short banks serve the harness's causal probes."""
    n = len(x)
    if n > STEPS * BATCH or (n > BATCH and n % BATCH):
        raise ValueError("Expected at most 2048 complete updates")
    step = (torch.arange(n) // BATCH)[:, None]
    alpha = ((1535.5 - step) / 512).clamp(0, 1)
    r = x[:, 0, :META].view(n, COUNT, 4)
    if method in SOURCES:
        a, b = episodes("direct", seed, n, train=True)
        if not torch.equal(x[..., META:], a[..., META:]):
            raise ValueError("Different query")
        direct = a[:, 0, :META].view(n, COUNT, 4)
        if not torch.equal(r[..., [0, 1, 3]], direct[..., [0, 1, 3]]):
            raise ValueError("Different calibration")
        if method == "abrupt":
            alpha = (step < 1280).float()
        r[..., 2].lerp_(direct[..., 2], alpha)
        y.lerp_(b, alpha[..., None])
    elif method == "gain":
        r[..., 2] *= 1 + 0.5 * alpha
        y *= 1 + 0.5 * alpha[..., None]
    elif method in METHODS:
        if method != "targets":
            r[..., 2] = emphasize(r[..., 2], r[..., 3], alpha)
        if method != "inputs":
            y[..., 0] = emphasize(y[..., 0], x[..., -1], alpha)
    else:
        raise ValueError(method)
    if method in ("shuffle", "random") and n > BATCH:
        blocks = n // BATCH
        order = np.arange(blocks)
        np.random.default_rng([85501, seed]).shuffle(order[:1536])
        rows = (order[:, None] * BATCH + np.arange(BATCH)).ravel()
        return x[rows], y[rows]
    return x, y


class Course(Context):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        data = super().batches(seed, eval_size, train_size, case_seed=case_seed)
        if train_size:
            data["train"] = prepare(*data["train"], self.name.split("_")[-1], seed)
        return data


@contextmanager
def installed():
    tasks = {n: Course(n, "paths", META + 3, 1, "longer", "rmse", 0.25) for n in NAMES}
    with (
        contexts.installed(),
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (5, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 0.25 for n in tasks}),
    ):
        yield
