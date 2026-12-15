"""Predict a succession of bounded rotations from two-letter calibration records."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from extension import paths
from harness import TASKS, Task
from latent import summarize

LAWS = ("anchor", "line", "soft")
DESIGNS = ("nominal", "end", "mid")
NOISE = 0.05


def coefficients(law, seed):
    if law == "anchor":
        return np.array([0.17, -0.24]), 0.72, 0.0
    if law not in LAWS:
        raise ValueError(law)
    rng = np.random.default_rng([1_503_411, seed])
    return (
        rng.uniform(-0.3, 0.3, 2),
        rng.choice([-1, 1]) * rng.uniform(0.45, 0.85),
        rng.uniform(0.7, 1.5) if law == "soft" else 0.0,
    )


def simulate(x, params, *, clock="state"):
    """The label time can differ from the time at which we carry the state forward."""
    eta, slope, kappa = params
    if clock not in ("state", "power", "local"):
        raise ValueError(clock)
    z, v = np.exp(1j * x[:, 0, :2].astype(float)).T
    w = np.zeros(len(x), complex)
    pz = pv = np.ones(len(x))
    pw = last = prior = np.zeros(len(x))
    positions, energies, coordinates = [], [], []
    for j, row in enumerate(x.astype(float).transpose(1, 2, 0)):
        bit, read, h = row[-3:]
        change = bit == 1
        t = np.pi / 2 * h
        a, b = np.where(change, v, z), np.where(change, z, v)
        px, py = np.where(change, pv, pz), np.where(change, pz, pv)
        # Either command selects a unit spectator initially. On the second letter
        # its squared norm, if a switch occurs, is the first return's sine squared.
        power = py if j < 2 else np.abs(b) ** 2
        if clock == "local":
            control = 1 - last * (prior != bit)
        elif clock == "power":
            control = py
        else:
            control = power
        gain = 1 + slope * (control - 1) / (1 + kappa * (control - 1) ** 2)
        mult = b * np.exp(1j * eta[change.astype(int)])

        def pair(dt):
            arg = dt * gain * np.sqrt(power)
            c = np.cos(arg)
            s = dt * gain * np.sinc(arg / np.pi)
            return -c * w + s * mult * a, c * a + s * mult.conj() * w

        measured, _ = pair(read * t)
        positions.append((measured * b).real)
        energies.append(control)
        u, w = pair(t)
        z, v = np.where(change, z, u), np.where(change, u, v)
        coordinates.append(np.stack((z, v, w), 1))
        c = np.where(h == 1, 0.0, np.cos(t) ** 2)
        px, pw = (1 - c) * px + c * pw, c * px + (1 - c) * pw
        pz, pv = np.where(change, pz, px), np.where(change, px, pv)
        last, prior = c, bit
    return np.stack(positions, 1), np.stack(energies, 1), np.stack(coordinates, 1)


def samples(rng, n, length, lo, hi):
    x = np.zeros((n, length, 6), np.float32)
    x[:, 0, :2] = rng.uniform(-np.pi, np.pi, (n, 2))
    x[:, 0, 2] = 1
    x[..., 3] = rng.integers(2, size=(n, length))
    x[..., 4] = 1
    x[..., 5] = np.arccos(rng.uniform(lo, hi, (n, length))) * (2 / np.pi)
    return x


def calibration(rng, n, design):
    if design not in DESIGNS:
        raise ValueError(design)
    x = samples(rng, n, 2, 0.08, 0.16)
    x[:, 1, -1] = 1.0
    if design == "nominal":
        x[:, 0, -1] = 1.0
    if design == "mid":
        x[:, 1, -2] = 0.5
    return x


class Exchange(Task):
    @property
    def length(self):
        return 2

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        _, law, design = self.name.split("_")
        params = coefficients(law, seed)
        bank = {}

        def add(name, x, noise=None):
            y = simulate(x, params)[0]
            if noise is not None:
                y += noise.normal(0, NOISE, y.shape)
            bank[name] = (torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)[..., None]))

        if train_size:
            rng = np.random.default_rng([1_503_413, seed])
            add("train", calibration(rng, train_size, design), rng)
        rng = np.random.default_rng([1_503_415, seed if case_seed is None else case_seed])
        add("id", calibration(rng, eval_size, design))
        base = samples(rng, eval_size, 16, 0.35, 0.60)
        small = base.copy()
        small[..., 5] = np.arccos(rng.uniform(0.08, 0.16, small.shape[:2])) * (2 / np.pi)
        same = base.copy()
        same[..., 5] = 1
        for n in (2, 8, 16):
            add(f"nominal{n}", same[:, :n])
        for x, label in [(small, "small"), (base, "large")]:
            for n in (2, 3, 4, 8):
                add(label + str(n), x[:, :n])
            twin = x[:, :3].copy()
            twin[:, 1, 3] = twin[:, 0, 3]
            twin[:, 2, 3] = 1 - twin[:, 0, 3]
            twin[:, 2, -1] = 1
            add(label + "_repeat", twin)
            twin = twin.copy()
            twin[:, 2, -2] = 0.5
            add(label + "_inside", twin)
        return bank


@contextmanager
def installed():
    tasks = {
        name: Exchange(name, "paths", 6, 1, "large4", "terminal", 1.0)
        for name in (f"exchange_{k}_{d}" for k in LAWS for d in DESIGNS)
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
