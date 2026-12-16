"""Unknown single-coordinate velocities in five control channels, at constant speed and norm."""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import mixing
import readouts
from harness import TASKS, evaluation

LAWS = ("circle", "ripple", "loops")
PANELS = tuple(f"{law}_{amp}" for law, amp in product(LAWS, mixing.AMPLITUDES))
LENGTHS = dict(two=2, id=4, eight=8, mixed=16, m24=24)
SPLITS = (*LENGTHS, "halves", "fine", "other", "joint")


@dataclass(frozen=True)
class System:
    law: str
    axes: np.ndarray
    bases: np.ndarray
    angles: np.ndarray
    orders: np.ndarray
    strength: np.ndarray
    normals: np.ndarray

    def field(self, k, x, derivative=False):
        """Value, or derivative with respect to the held angle. Inputs share the same shape."""
        f = self.bases[k]
        a, b = f[..., 0, :], f[..., 1, :]
        t = x + self.angles[k]
        h = self.orders[k]
        if self.law == "loops":
            tau = 2 * np.arccos(x.dtype.type(-1))
            idx = (np.floor((t % tau) * h / tau).astype(int)) % h
            r = (1 / h.astype(x.dtype))[..., None]
            u = r * a + np.sqrt(1 - r * r) * self.normals[k, idx]
            c, s = np.cos(h * t)[..., None], np.sin(h * t)[..., None]
            if derivative:
                return c * b - s * u
            return a + r * ((c - 1) * u + s * b)
        c, s = np.cos(t)[..., None], np.sin(t)[..., None]
        v = c * b - s * a if derivative else c * a + s * b
        if self.law == "circle":
            return v
        q = self.strength[k][..., None]
        c, s = np.cos(h * t)[..., None], np.sin(h * t)[..., None]
        d, e, g = f[..., 2, :], f[..., 3, :], f[..., 4, :]
        if derivative:
            w = c * e - s * d
        else:
            r = (1 / h.astype(x.dtype))[..., None]
            w = r * (c * d + s * e) + np.sqrt(1 - r * r) * g
        return np.sqrt(1 - q * q) * v + q * w


def system(seed, law):
    if law not in LAWS:
        raise ValueError(law)
    rng = np.random.default_rng([61011, seed])
    axes = rng.permutation([0, 0, 1, 1])
    q, u = np.linalg.qr(rng.normal(size=(4, 5, 5)))
    bases = q * np.sign(u.diagonal(axis1=1, axis2=2))[:, None, :]
    angle = rng.uniform(-np.pi, np.pi, 4)
    orders = rng.permutation([2, 3, 5, 7])
    strength = rng.uniform(0.55, 0.9, 4)
    d = rng.normal(size=(4, 7, 3))
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    normals = d @ bases[:, 2:, :]
    return System(law, axes, bases, angle, orders, strength, normals)


def generate(seed, train, n, length, amplitude):
    if n < 2 or (not train and n % 2):
        raise ValueError("Use an even number of test paths")
    x = np.zeros((n, length, 15), np.float32)
    rng = np.random.default_rng([61013, seed, int(train)])
    x[:, 0, :2] = rng.uniform(-np.pi, np.pi, (n, 2))
    x[:, -1, 11:13] = np.eye(2)[rng.integers(2, size=n)]
    x[:, -1, 13] = rng.uniform(-np.pi, np.pi, n)
    if not train:
        x[1::2, 0, :2] = x[::2, 0, :2]
        x[1::2, -1, 11:14] = x[::2, -1, 11:14]
    x[..., 2:6] = np.eye(4)[rng.integers(4, size=(n, length))]
    z = rng.standard_normal((n, length, 6))
    x[..., 6:11] = amplitude * z[..., :5] / np.linalg.norm(z, axis=2, keepdims=True)
    x[..., 14] = 1
    return x


def prefix(x, length, folds=1):
    if not 1 <= length <= x.shape[1] or folds < 1:
        raise ValueError((length, folds))
    a = np.repeat(x[:, :length], folds, axis=1)
    a[:, 1:, :2] = 0
    a[:, :-1, 11:14] = 0
    a[:, -1, 11:14] = x[:, -1, 11:14]
    a[..., -1] /= folds
    return a


def observe(x, sys, dtype=np.float64):
    z = x[:, 0, :2].astype(dtype)
    n = np.arange(len(x))
    for t in x.transpose(1, 0, 2):
        k = t[:, 2:6].argmax(-1)
        i = sys.axes[k]
        vel = sys.field(k, z[n, i])
        z[n, 1 - i] += t[:, -1] * (t[:, 6:11] * vel).sum(-1)
    j = x[:, -1, 11:13].argmax(-1)
    return np.sqrt(dtype(2)) * np.cos(z[n, j] + x[:, -1, 13])


class Task(mixing.Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed not in (None, seed):
            raise ValueError("Changing systems mid-evaluation is unsupported")
        _, law, level = self.name.split("_")
        sys = system(seed, law)
        amp = mixing.AMPLITUDES[level]
        full = generate(seed, False, eval_size, 24, amp)
        other = generate(
            seed, False, eval_size, 24, mixing.AMPLITUDES["strong" if level == "mild" else "mild"]
        )
        xs = {}
        if train_size:
            xs["train"] = generate(seed, True, train_size, 4, amp)
        xs.update({k: prefix(full, n) for k, n in LENGTHS.items()})
        xs.update(
            halves=prefix(full, 1, 2),
            fine=prefix(full, 16, 2),
            other=prefix(other, 4),
            joint=prefix(other, 16),
        )
        bank = {}
        for key, x in xs.items():
            y = np.zeros((*x.shape[:2], 1), np.float32)
            value = observe(x, sys)
            if key == "train":
                value += mixing.noise(seed, train_size)
            elif x.shape[1] >= 8:
                high = observe(x, sys, np.longdouble)
                if np.max(abs(value - high)) > 1e-5:
                    raise ValueError("Check forecast reference precision")
                value = high
            y[:, -1, 0] = value
            bank[key] = torch.from_numpy(x), torch.from_numpy(y)
        return bank


def summarize(predictions, targets):
    results = readouts.summarize(predictions, targets)
    for k, y in targets.items():
        truth, fit = (
            np.diff(v[:, -1, 0].astype(float).reshape(-1, 2), axis=1) for v in (y, predictions[k])
        )
        power = np.mean(truth**2) / 2
        results[k]["power"] = power
        if power > 0:
            results[k]["response"] = 1 - np.mean((truth - fit) ** 2) / (2 * power)
    return results


@contextmanager
def installed():
    tasks = {
        n: Task(n, "measured", 15, 1, "mixed", "rmse") for n in ("curves_" + k for k in PANELS)
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(evaluation, "measured", SimpleNamespace(WARM=-1, summarize=summarize)),
    ):
        yield
