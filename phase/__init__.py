"""Endpoint observations of free rotations and a driven quartic oscillator."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from scipy.special import ellipj, ellipkinc
import torch

from extension import paths
from harness import TASKS, Task
from latent import summarize

LAWS = ("iso", "spin", "soft", "duff")
OMEGA, SLOPE = np.pi / 4, np.pi / 2
K, BETA = 0.64, 2.2


def quartic(q, v, h):
    """Exact undamped Duffing solution on a hold, in position and true velocity."""
    power = v * v + K * q * q + BETA * q**4 / 2
    spring = np.sqrt(K * K + 2 * BETA * power)
    amplitude2 = 2 * power / (K + spring)
    rate = np.sqrt(spring)
    m = BETA * amplitude2 / (2 * spring)
    # cn' = -sn dn. Recover the quadrant without dividing by amplitude.
    dn_rate = np.sqrt(spring - BETA * (amplitude2 - q * q) / 2)
    origin = ellipkinc(np.arctan2(-v / dn_rate, q), m)
    sn, cn, dn, _ = ellipj(origin + rate * h, m)
    amplitude = np.sqrt(amplitude2)
    return amplitude * cn, -amplitude * rate * sn * dn


def simulate(x, law):
    if law not in LAWS:
        raise ValueError(law)
    z = np.zeros(len(x), np.complex128)
    y = np.empty(x.shape[:2])
    for j, (u, h) in enumerate(x.astype(float).transpose(1, 2, 0)):
        e = z - u
        if law == "duff":
            q, v = quartic(e.real, e.imag, h)
            z = u + q + 1j * v
        else:
            p = abs(e) ** 2
            rate = OMEGA + SLOPE * p
            if law == "iso":
                rate = np.pi / 3
            if law == "soft":
                rate = 0.83 + 1.65 * p / (1 + 0.68 * p)
            z = u + e * np.exp(1j * h * rate)
        y[:, j] = z.real
    return y


def episodes(rng, n):
    x = np.zeros((n, 24, 2), np.float32)
    x[..., 1] = rng.uniform(0.125, 0.25, (n, 24))
    x[:, 0, 0] = rng.choice([-1, 1], n) * rng.uniform(0.35, 0.6, n)
    x[:, 0, 1] = rng.uniform(0.8, 1.9, n)
    x[:, 5, 0] = rng.choice([-1, 1], n) * rng.uniform(0.1, 0.35, n)
    x[:, 5, 1] = rng.uniform(0.4, 0.8, n)
    return x


class PhaseTask(Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        law = self.name.removeprefix("phase_")
        data = {}

        def add(split, x):
            y = simulate(x, law)
            data[split] = torch.from_numpy(x), torch.from_numpy(y[..., None].astype(np.float32))

        def mixed(rng, n):
            x = episodes(rng, n)
            x[::2, 5, 0] = 0
            x[::2, 5, 1] = rng.uniform(0.125, 0.25, len(x[::2]))
            return x

        if train_size:
            add("train", mixed(np.random.default_rng([1_912_110_000, seed]), train_size))
        rng = np.random.default_rng([1_912_110_001, seed if case_seed is None else case_seed])
        add("id", mixed(rng, eval_size))
        start = episodes(rng, eval_size)
        dt = rng.uniform(0.125, 0.25, eval_size).astype(np.float32)
        for name, cut in (("release", 1), ("change", 6)):
            for suffix, scale, count in (
                ("4", 16, 1),
                ("16", 64, 1),
                ("", 256, 1),
                ("256", 1024, 1),
                ("_steps", 1, 256),
            ):
                tail = np.zeros((eval_size, count, 2), np.float32)
                tail[..., 1] = scale * dt[:, None]
                add(name + suffix, np.concatenate((start[:, :cut], tail), axis=1))
        return data


@contextmanager
def installed():
    tasks = {
        "phase_" + law: PhaseTask("phase_" + law, "paths", 2, 1, "change", "terminal", 0.1875)
        for law in LAWS
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
