"""Random smooth shears with a single noisy terminal projection."""

from contextlib import contextmanager
from unittest.mock import patch

import mpmath as mp
import numpy as np
import torch

import readouts
from harness import TASKS

NOISE = 0.2
AMPLITUDES = {"mild": 0.75, "strong": 3.0}
LENGTHS = dict(two=2, id=4, eight=8, mixed=16, m24=24, m32=32, m48=48, m64=64, m96=96)


def phases(seed):
    return np.random.default_rng([59011, seed]).uniform(-np.pi, np.pi, 4)


def generate(seed, train, n, length, amplitude):
    """Start angles, held axis and channel (one-hot), u,v, final coordinate, gamma and dt."""
    rng = np.random.default_rng([59013, seed, int(train)])
    x = np.zeros((n, length, 12), np.float32)
    x[:, 0, :2] = rng.uniform(-np.pi, np.pi, (n, 2))
    x[:, -1, 8:10] = np.eye(2)[rng.integers(2, size=n)]
    x[:, -1, 10] = rng.uniform(-np.pi, np.pi, n)
    x[..., 2:6] = np.eye(4)[rng.integers(4, size=(n, length))]
    z = rng.standard_normal((n, length, 6))
    x[..., 6:8] = amplitude * z[..., :2] / np.linalg.norm(z, axis=2, keepdims=True)
    x[..., 11] = 1
    return x


def prefix(x, length, folds=1):
    if not 1 <= length <= x.shape[1] or folds < 1:
        raise ValueError((length, folds))
    a = np.repeat(x[:, :length], folds, axis=1)
    a[:, 1:, :2] = 0
    a[:, :-1, 8:11] = 0
    a[:, -1, 8:11] = x[:, -1, 8:11]
    a[..., -1] /= folds
    return a


def observe(x, theta, dtype=np.float64):
    row = np.arange(len(x))
    state = x[:, 0, :2].astype(dtype)
    for t in x.transpose(1, 0, 2):
        k = t[:, 2:6].argmax(1)
        i = k // 2
        a = state[row, i] + theta[k]
        state[row, 1 - i] += t[:, -1] * (t[:, 6] * np.sin(a) + t[:, 7] * np.cos(a))
    q = x[:, -1, 8:10].argmax(1)
    return np.sqrt(dtype(2)) * np.cos(state[row, q] + x[:, -1, 10])


def precise(path, theta):
    with mp.workdps(80):
        z = list(map(mp.mpf, path[0, :2].tolist()))
        for t in path:
            k = t[2:6].argmax()
            i = k // 2
            a = z[i] + float(theta[k])
            z[1 - i] += float(t[-1]) * (float(t[6]) * mp.sin(a) + float(t[7]) * mp.cos(a))
        return float(mp.sqrt(2) * mp.cos(z[path[-1, 8:10].argmax()] + float(path[-1, 10])))


def reference(x, theta):
    y = observe(x, theta)
    if x.shape[1] > 8:
        # Recompute sensitive trajectories before rounding to the harness precision.
        wide = observe(x, theta, np.longdouble)
        for i in np.flatnonzero(np.abs(wide - y) > 1e-8):
            wide[i] = precise(x[i], theta)
        y = np.asarray(wide, dtype=float)
    return y


def noise(seed, n):
    return np.random.default_rng([59017, seed]).normal(0, NOISE, n)


class Task(readouts.ReadoutTask):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed not in (None, seed):
            raise ValueError("Each system has its own phases")
        theta = phases(seed)
        level = self.name.removeprefix("mixing_")
        amp = AMPLITUDES[level]
        other = AMPLITUDES["strong" if level == "mild" else "mild"]
        full = generate(seed, False, eval_size, max(LENGTHS.values()), amp)
        changed = full.copy()
        changed[..., 6:8] *= other / amp
        xs = {}
        if train_size:
            xs["train"] = generate(seed, True, train_size, self.length, amp)
        xs.update({k: prefix(full, n) for k, n in LENGTHS.items()})
        xs.update(
            halves=prefix(full, 1, 2),
            fine=prefix(full, 16, 2),
            other=prefix(changed, 4),
            joint=prefix(changed, 16),
        )
        bank = {}
        for k, x in xs.items():
            y = np.zeros((*x.shape[:2], 1), np.float32)
            if k == "fine":
                y[:, -1, 0] = bank["mixed"][1][:, -1, 0].numpy()
            else:
                value = reference(x, theta)
                if k == "train":
                    value += noise(seed, train_size)
                y[:, -1, 0] = value
            bank[k] = torch.from_numpy(x), torch.from_numpy(y)
        return bank


@contextmanager
def installed():
    tasks = {
        name: Task(name, "measured", 12, 1, "mixed", "rmse")
        for name in ("mixing_" + k for k in AMPLITUDES)
    }
    with readouts.installed(), patch.dict(TASKS, tasks, clear=True):
        yield
