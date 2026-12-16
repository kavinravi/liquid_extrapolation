"""Can one late scalar reading per start teach a model to switch commands?"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from harness import TASKS, Task, evaluation

TAU = 2 * np.pi
LAWS = ("slow", "linear", "cross", "ripple", "fullp", "fullm", "weakp", "weakm", "blindp", "blindm")
SPLITS = ("train", "id", "switch", "short", "mixed", "early", "long", "compose", "chain", "fine")


def system(seed, law):
    if law not in LAWS:
        raise ValueError(law)
    rng = np.random.default_rng([51001, seed])
    drift = rng.uniform([[0.38, 0.90], [0.77, 0.31]], [[0.48, 1.10], [0.97, 0.41]])
    amplitude = rng.uniform([0.30, 0.32], [0.42, 0.44])
    phase = rng.random(7)
    if law.startswith(("full", "weak", "blind")):
        amplitude[0] = 0.0
        if law.endswith("m"):
            drift[0, 1] *= -1
    if law == "linear":
        amplitude[:] = 0.0
    if law == "slow":
        drift *= 0.25
        amplitude *= 0.25
    # Coefficients of cos and sin for the k=1 and k=2 modes of each shear.
    mag = np.column_stack((amplitude, np.full(2, 0.14 if law == "ripple" else 0.0)))
    angle = TAU * phase[:4].reshape(2, 2)
    shear = mag[..., None] * np.stack((np.cos(angle), np.sin(angle)), -1)
    rho = 0.0 if law.startswith("blind") else 0.06 if law.startswith("weak") else 0.8
    mix = 0.35 if law == "ripple" else 0.0
    sensor = np.array([1.0, rho, mix])[:, None] * np.column_stack(
        (np.cos(TAU * phase[4:]), np.sin(TAU * phase[4:]))
    )
    return drift, shear, sensor


def step(z, a, t, drift, shear):
    row = np.arange(len(z))
    v = drift[a]
    d = t[:, None] * v
    shift = d[row, a, None] * [1, 2]
    mid = z[row, a, None] * [1, 2] + shift / 2
    trig = np.stack((np.cos(TAU * mid), np.sin(TAU * mid)), -1)
    d[row, 1 - a] += t * ((trig * shear[a]).sum(-1) * np.sinc(shift)).sum(-1)
    return z + d


def observe(z, sensor):
    arg = TAU * np.column_stack((z, z.sum(1)))
    # Explicit sums make results independent of the layout of the observation batch.
    return (np.cos(arg) * sensor[:, 0] + np.sin(arg) * sensor[:, 1]).sum(-1)


def simulate(inputs, parameters):
    drift, shear, sensor = parameters
    z = inputs[:, 0, :2].astype(float)
    for a, _, t in inputs[..., 2:].transpose(1, 2, 0):
        z = step(z, a.astype(int), t.astype(float), drift, shear)
    return z, observe(z, sensor)


def generate(seed, split, n):
    # Pair Switch with ID and Fine with Mixed. Every other split has its own start bank.
    source = {"switch": "id", "fine": "mixed"}.get(split, split)
    rng = np.random.default_rng([51007, seed, SPLITS.index(source)])
    z = rng.random((n, 2))
    a = rng.permutation(np.arange(n) % 2)[:, None]
    if split in ("mixed", "early", "chain", "fine"):
        blocks = 6 if split == "chain" else 1
        cmd = (rng.random((n, blocks, 4)).argsort(2) < 2).reshape(n, -1)
        t = rng.uniform(*((0.03125, 0.1875) if split == "early" else (0.25, 0.5)), cmd.shape)
    elif split == "compose":
        cmd = np.repeat(np.hstack((a, 1 - a)), 4, axis=1)
        t = np.repeat(rng.uniform(0.25, 0.5, size=(n, 2)), 4, axis=1)
    else:
        length = 8 if split == "long" else 4
        cmd = np.repeat(a, length, 1)
        t = rng.uniform(*((0.03125, 0.1875) if split == "short" else (0.25, 0.5)), (n, 1))
        t = np.repeat(t, length, 1)
        if split == "switch":
            cmd[:, 2:] = 1 - a
    if split == "fine":
        cmd = np.repeat(cmd, 4, 1)
        t = np.repeat(t / 4, 4, 1)
    x = np.zeros((*t.shape, 5), np.float32)
    x[:, 0, :2] = z
    x[..., 2] = cmd
    x[:, -1, 3] = 1
    x[..., 4] = t
    return x


class ReadoutTask(Task):
    @property
    def length(self):
        return 4

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed is not None and case_seed != seed:
            raise ValueError("Each model and system share a seed")
        params = system(seed, self.name.removeprefix("readouts_"))
        bank = {}
        for split in SPLITS:
            n = train_size if split == "train" else eval_size
            if n:
                x = generate(seed, split, n)
                y = np.zeros((*x.shape[:2], 1), np.float32)
                y[:, -1, 0] = simulate(x, params)[1]
                bank[split] = torch.from_numpy(x), torch.from_numpy(y)
        return bank


def summarize(predictions, targets):
    result = {}
    for k, y in targets.items():
        p = predictions[k]
        if np.any(p[:, :-1]) or np.any(y[:, :-1]):
            raise ValueError("Only the last token may be scored")
        err = p[:, -1].astype(float) - y[:, -1]
        result[k] = dict(
            rmse=np.sqrt(np.mean(err**2)),
            zero=np.sqrt(np.mean(y[:, -1].astype(float) ** 2)),
            peak=np.max(abs(err)),
        )
    if "fine" in result:
        diff = predictions["fine"][:, -1].astype(float) - predictions["mixed"][:, -1]
        result["fine"]["consistency"] = np.sqrt(np.mean(diff**2))
    return result


@contextmanager
def installed():
    tasks = {
        name: ReadoutTask(name, "measured", 5, 1, "switch", "rmse")
        for name in ("readouts_" + k for k in LAWS)
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(evaluation, "measured", SimpleNamespace(WARM=-1, summarize=summarize)),
    ):
        yield
