"""A longer, weaker record of noisy measurements of a hidden binary process."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from extension import paths
from harness import TASKS, Task
from latent import summarize

SYSTEMS = dict(
    still=(0.0, (1.7,) * 4), drift=(2.8, (1.7,) * 4), array=(2.8, (2.4, -1.2, 1.5, -1.8))
)
SPLITS = ("train", "id", "mild", "weak", "uneven", "long", "coarse")
LENGTHS = (16, 16, 64, 256, 256, 128, 16)


def posterior(x, kappa, gains):
    """Evaluate the teacher from rounded sensor inputs, with no access to latent signs."""
    x = x.astype(float)
    dt = x[..., -1]
    gain = x[..., :4] @ np.asarray(gains)
    score = x[..., 4] * np.sqrt(dt) * gain
    if kappa == 0:
        return np.tanh(np.cumsum(score, axis=1))
    out = np.empty_like(dt)
    state = np.zeros(len(x))
    for j in range(dt.shape[1]):
        prior = state * np.exp(-kappa * dt[:, j])
        state = out[:, j] = np.tanh(np.arctanh(prior) + score[:, j])
    return out


def generate(system, seed, count, split):
    kappa, gains = SYSTEMS[system]
    i = SPLITS.index(split)
    n = LENGTHS[i]
    rng = np.random.default_rng([22429, seed, i])
    a = (count, n)
    if split in ("train", "id", "long"):
        dt = rng.uniform(0.04, 0.085, a)
    elif split == "uneven":
        dt = np.exp(rng.uniform(-2.0, 2.0, a))
        dt /= dt.sum(1, keepdims=True)
    else:
        dt = np.full(a, 0.25 if split == "coarse" else 1 / n)
    dt = dt.astype(np.float32)
    ids = rng.integers(4, size=a)
    draws = rng.random(a)
    flip = draws < -0.5 * np.expm1(-kappa * dt.astype(float))
    flip[:, 0] = draws[:, 0] < 0.5
    sign = np.cumprod(1 - 2 * flip, axis=1, dtype=np.int8)
    z = rng.normal(size=a)
    x = np.empty((count, n, 7), dtype=np.float32)
    x[..., :4] = np.eye(4)[ids]
    x[..., 4] = z + sign * np.sqrt(dt.astype(float)) * np.asarray(gains)[ids]
    x[..., 5] = np.sqrt(dt) * x[..., 4]
    x[..., 6] = dt
    return x, sign, z, draws


class Filtering(Task):
    @property
    def length(self):
        return LENGTHS[0]

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        name = self.name.removeprefix("evidence_")
        bank = {}
        for split in SPLITS:
            train = split == "train"
            if train and not train_size:
                continue
            draw = seed if train or case_seed is None else case_seed
            x, y, _, _ = generate(name, draw, train_size if train else eval_size, split)
            if not train:
                y = posterior(x, *SYSTEMS[name])
            bank[split] = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)[..., None])
        x, y = bank["weak"]
        opposite = x.clone()
        opposite[..., 4:6].neg_()
        bank["mirror"] = opposite, -y
        return bank


@contextmanager
def installed():
    tasks = {
        "evidence_" + s: Filtering("evidence_" + s, "paths", 7, 1, "weak", "terminal")
        for s in SYSTEMS
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
