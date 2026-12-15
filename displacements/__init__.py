"""Two displacements in training, then extrapolate in time and number of displacements."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

import keyed
from harness import TASKS
from keyed import SIZE, WIDTH, Recall

FAMILIES = ("anchor", "line", "ripple", "decay")


def coefficients(law, seed):
    if law not in FAMILIES:
        raise ValueError(law)
    if law == "anchor":
        return 0.82, 1.47, 0.0, 0.0, 0.0, 0.0, 0.0
    rng = np.random.default_rng([1_540_715, seed])
    w, g = rng.uniform(0.79, 1.02), rng.uniform(1.12, 1.62)
    if law == "ripple":
        return (
            w,
            g,
            0.0,
            rng.uniform(0.4, 0.85),
            rng.uniform(0.055, 0.105),
            rng.uniform(3.3, 5.7),
            rng.uniform(0, 2 * np.pi),
        )
    return w, g, (rng.uniform(0.032, 0.055) if law == "decay" else 0.0), 0.0, 0.0, 0.0, 0.0


def simulate(x, params):
    w, g, d, b, a, k, phi = params
    z = np.zeros(len(x), complex)
    ys, powers = [], []
    for center, t in keyed.commands(x).astype(float).transpose(1, 2, 0):
        e = z - center
        p = abs(e) ** 2
        if d:
            angle = w * t - g * p * np.expm1(-2 * d * t) / (2 * d)
        else:
            angle = t * (w + g * p / (1 + b * p) + a * (np.sin(k * p + phi) - np.sin(phi)))
        z = center + e * np.exp(-d * t + 1j * angle)
        ys.append(z.real)
        powers.append(p)
    return np.stack(ys, 1), np.stack(powers, 1)


def histories(rng, n, count):
    x = np.zeros((n, SIZE + 2 * count, WIDTH), np.float32)
    x[:, :SIZE, :SIZE] = np.eye(SIZE)[rng.random((n, SIZE)).argsort(1)]
    x[:, :SIZE, SIZE] = rng.choice([-1.0, 1.0], (n, SIZE)) * rng.uniform(0.35, 0.6, (n, SIZE))
    keys = rng.random((n, SIZE)).argsort(1)
    for j in range(count):
        pos = SIZE + 2 * j
        x[np.arange(n), pos, keys[:, j % SIZE]] = 1
        x[:, pos, -2] = 1 if j == 0 else 0.5
        x[:, pos, -1] = rng.uniform(0.8, 1.9, n) if j == 0 else rng.uniform(0.4, 0.8, n)
        x[:, pos + 1, -1] = rng.uniform(0.5, 1, n)
    return x


class Pulses(Recall):
    @property
    def length(self):
        return SIZE + 4

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        law = self.name.removeprefix("pulses_")
        params = coefficients(law, seed)
        bank = {}

        def add(name, x):
            y, _ = simulate(x, params)
            bank[name] = (torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)[..., None]))

        if train_size:
            add("train", histories(np.random.default_rng([1_540_717, seed]), train_size, 2))
        rng = np.random.default_rng([1_540_719, seed if case_seed is None else case_seed])
        add("id", histories(rng, eval_size, 2))
        base = histories(rng, eval_size, 12)
        last = base[:, SIZE + 5, -1].copy()

        def end(name, source, count, multiple=64, parts=1):
            tail = np.zeros((eval_size, parts, WIDTH), np.float32)
            tail[:, :, -1] = last[:, None] * (multiple / parts)
            add(name, np.concatenate((source[:, : SIZE + 2 * count - 1], tail), 1))

        end("one", base, 1)
        end("two", base, 2)
        end("third_short", base, 3, 1)
        end("third_mild", base, 3, 16)
        end("third", base, 3)
        end("third_long", base, 3, 256)
        end("third_steps", base, 3, 64, 64)
        repeat = base.copy()
        repeat[:, SIZE + 4, :SIZE] = repeat[:, SIZE, :SIZE]
        end("reuse", repeat, 3)
        end("four", base, 4)
        end("twelve", base, 12)
        end("twelve_short", base, 12, 1)
        return bank


@contextmanager
def installed():
    tasks = {
        "pulses_" + k: Pulses("pulses_" + k, "paths", WIDTH, 1, "third", "terminal", 0.75)
        for k in FAMILIES
    }
    with keyed.installed(), patch.dict(TASKS, tasks, clear=True):
        yield
