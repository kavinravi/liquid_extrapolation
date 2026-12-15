"""Conditional oscillator forecasts. The system setting is observed only through a noisy prefix."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from extension import paths
from harness import TASKS, Task
from keyed import LOOKUP, SIZE
from latent import summarize

D = 0.4
NOISE = 0.0075
LAWS = ("level", "slope", "blind", "open")
FEATURES = SIZE + 4


def rate(p, c, law, sign=1):
    if law == "level":
        return 1.23 + 0.27 * c
    if law == "slope":
        return 1 + 0.56 * p + c * (0.22 + 0.15 * p)
    if law not in ("blind", "open"):
        raise ValueError(law)
    g = 1.13 + 0.47 * p / (1 + 0.5 * p) + 0.145 * np.sin(4 * p)
    return (
        g
        + c * (0.28 - 0.15 * np.sin(2.5 * p))
        + sign * 0.24 * (c * c - D * D) * (0.8 + 0.2 * np.cos(3.1 * p))
    )


def simulate(x, c, law, sign=1):
    """Use the latent setting and rounded commands, never the displayed measurement."""
    z = np.zeros(len(x), complex)
    y = np.zeros(x.shape[:2])
    for j in range(SIZE, x.shape[1]):
        u, h = x[:, j, [SIZE + 1, -1]].astype(float).T
        v = z - u
        z = u + v * np.exp(1j * h * rate(abs(v) ** 2, c, law, sign))
        y[:, j] = z.real
    return y


def histories(rng, n, design):
    """Couple all random numbers across changes in support, including repeated test histories."""
    signs = rng.choice([-1.0, 1.0], (n, SIZE))
    draws = rng.random((n, SIZE))
    if design == "binary":
        values = signs * D
    elif design == "ternary":
        values = signs * (draws < 0.5) * np.sqrt(2) * D
    elif design == "outside":
        values = signs * (0.68 + 0.27 * draws)
    else:
        raise ValueError(design)
    measurements = values + rng.normal(size=values.shape) * NOISE
    key = rng.random((n, SIZE)).argsort(1)
    query = rng.integers(SIZE, size=n)
    x = np.zeros((n, SIZE + 8, FEATURES), np.float32)
    x[:, :SIZE, :SIZE] = np.eye(SIZE)[key]
    x[:, :SIZE, SIZE] = np.take_along_axis(measurements, key, 1)
    x[:, SIZE:, :SIZE] = np.eye(SIZE)[query, None]
    x[:, SIZE:, -2] = 1
    x[:, SIZE:, -1] = rng.uniform(0.13, 0.32, (n, 8))
    x[:, SIZE, SIZE + 1] = rng.choice([-1.0, 1.0], n) * np.sqrt(rng.uniform(0.1, 0.6, n))
    x[:, SIZE, -1] = rng.uniform(0.65, 1.5, n)
    x[:, SIZE + 4, SIZE + 1] = rng.choice([-1.0, 1.0], n) * rng.uniform(0.12, 0.28, n)
    x[:, SIZE + 4, -1] = rng.uniform(0.3, 0.6, n)
    return x, values[np.arange(n), LOOKUP[query]], np.take_along_axis(values, key, 1)


def mixed(rng, n, design):
    x, c, _ = histories(rng, n, design)
    x[::2, SIZE + 4, SIZE + 1] = 0
    x[::2, SIZE + 4, -1] = rng.uniform(0.13, 0.32, len(x[::2]))
    return x, c


class Setting(Task):
    @property
    def length(self):
        return SIZE + 8

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        law = self.name.removeprefix("settings_")
        design = "ternary" if law == "open" else "binary"
        bank = {}

        def add(name, x, c, *, sign=1, noise=None):
            y = simulate(x, c, law, sign)
            if noise is not None:
                y[:, SIZE:] += noise.normal(0, 0.003, y[:, SIZE:].shape)
            bank[name] = (
                torch.from_numpy(x.copy()),
                torch.from_numpy(y.astype(np.float32)[..., None]),
            )

        if train_size:
            rng = np.random.default_rng([308773, seed])
            add("train", *mixed(rng, train_size, design), noise=rng)
        draw = seed if case_seed is None else case_seed
        add("id", *mixed(np.random.default_rng([308779, draw]), eval_size, design))
        rng = np.random.default_rng([308781, draw])
        base, c, clean = histories(rng, eval_size, "outside")
        add("outside", base, c)
        dt = rng.uniform(0.125, 0.25, eval_size).astype(np.float32)

        def hold(source, cut=5, scale=128, count=1):
            tail = np.repeat(source[:, SIZE : SIZE + 1], count, axis=1)
            tail[..., SIZE + 1] = 0
            tail[..., -1] = dt[:, None] * (scale / count)
            return np.concatenate((source[:, : SIZE + cut], tail), 1)

        main = hold(base)
        add("joint", main, c)
        add("mild", hold(base, scale=32), c)
        add("far", hold(base, scale=512), c)
        add("split", hold(base, count=128), c)
        add("release", hold(base, cut=1), c)
        exact = main.copy()
        exact[:, :SIZE, SIZE] = clean
        add("exact", exact, c)
        x, inside, _ = histories(np.random.default_rng([308781, draw]), eval_size, design)
        add("time", hold(x), inside)
        if law in ("blind", "open"):
            add("opposite", main, c, sign=-1)
            add("neutral", main, c, sign=0)
        return bank


@contextmanager
def installed():
    tasks = {
        "settings_" + k: Setting("settings_" + k, "paths", FEATURES, 1, "joint", "terminal", 0.2)
        for k in LAWS
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
