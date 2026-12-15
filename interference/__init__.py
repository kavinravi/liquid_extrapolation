"""Learn mixed rotation rates from two pulses with matched local statistics."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from exchange import NOISE, samples
from extension import paths
from harness import TASKS, Task
from latent import summarize

K = 6
DESIGNS = ("blind", "cross", "random")
LAWS = ("anchor", "mix", "scan", "soft")
HALF = np.pi / 2


def parameters(law, seed):
    if law == "anchor":
        return np.array([0.6, 0.35, -0.55]), 0.0
    if law not in LAWS:
        raise ValueError(law)
    rng = np.random.default_rng([1_553_009, seed])
    beta = rng.choice([-1, 1], 3) * rng.uniform([0.45, 0.22, 0.40], [0.75, 0.42, 0.70])
    if law == "scan":
        beta[0] = 0
    return beta, rng.uniform(0.7, 1.5) if law == "soft" else 0.0


def simulate(x, params):
    """The commanded angles and times are in units of pi/2. Carry the completed return."""
    beta, bend = params
    z, v = np.exp(1j * HALF * x[:, 0, :2].astype(float)).T
    w = np.zeros(len(x), complex)
    pz = pv = np.ones(len(x))
    pw = last = area = np.zeros(len(x))
    first = prior = x[:, 0, 3].astype(bool)
    aligned = x[np.arange(len(x)), 0, 1 - first.astype(int)] == 1
    fresh = np.ones(len(x), bool)
    positions, inputs, path = [], [], []
    for j, (bit, read, h) in enumerate(x[..., 3:].astype(float).transpose(1, 2, 0)):
        b = bit.astype(bool)
        a, y = np.where(b, v, z), np.where(b, z, v)
        px, py = np.where(b, pv, pz), np.where(b, pz, pv)
        p = np.abs(y) ** 2
        # First switch with spectator i has an exact alternating sum. This also
        # excludes roundoff as a signal in the blind training examples.
        p = np.where(fresh & aligned, np.cos(HALF * area) ** 2, p)
        p = np.where(fresh & (b == first), 1.0, p)
        terms = np.stack((p - 1, py - 1, -last * (b != prior)), axis=1)
        rate = 1 + (terms / (1 + bend * terms**2)) @ beta
        t = HALF * h * rate

        def pair(dt):
            arg = dt * np.sqrt(p)
            c = np.cos(arg)
            s = dt * np.sinc(arg / np.pi)
            return -c * w + s * y * a, c * a + s * y.conj() * w

        observed, _ = pair(read * t)
        positions.append((observed * y).real)
        inputs.append(terms)
        u, w = pair(t)
        z, v = np.where(b, z, u), np.where(b, u, v)
        path.append(np.stack((z, v, w), 1))
        last, prior = np.sin(HALF * (1 - h)) ** 2, b
        area = area + (-1) ** j * (1 - h)
        fresh = fresh & (b == first)
        px, pw = (1 - last) * px + last * pw, last * px + (1 - last) * pw
        pz, pv = np.where(b, pz, px), np.where(b, px, pv)
    return tuple(np.stack(values, 1) for values in (positions, inputs, path))


def calibration(rng, n, design, k=K):
    """Couple each four examples, preserving all windows of length k-3."""
    if design not in DESIGNS or k < 4 or k % 2 or n % 4:
        raise ValueError("Expected a known design, even k >=4 and a multiple of four examples")
    m = n // 4
    x = np.zeros((m, 4, k + 1, 6), np.float32)
    flip = rng.integers(2, size=(m, 1))
    theta = rng.uniform(-0.7, -0.3, (m, 1)) + rng.integers(2, size=(m, 1))
    x[:, :, 0, 0] = np.where(flip, 1.0, theta)
    x[:, :, 0, 1] = np.where(flip, theta, 1.0)
    x[:, :, 0, 2] = 1.0
    x[:, :, :-1, 3] = flip[..., None]
    x[:, :, -1, 3] = 1 - flip
    x[..., 4:] = 1.0
    x[:, :, -1, 4] = 0.5
    duration = np.arccos(rng.uniform(0.12, 0.18, (m, 1))) / HALF
    # Make all random draws common, including the indices of the random comparison.
    order = rng.permuted(np.tile(np.arange(4), (m, 1)), axis=1)
    pairs = rng.random((m, 4, k)).argsort(axis=2)[..., :2]
    if design != "random":
        pairs = np.array([[0, k - 1], [1, k - 2], [0, k - 2], [1, k - 1]])[
            order % (4 if design == "cross" else 2)
        ]
    x[np.arange(m)[:, None, None], np.arange(4)[None, :, None], pairs, 5] = duration[..., None]
    return x.reshape(n, k + 1, 6)


class Interference(Task):
    @property
    def length(self):
        return K + 1

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        _, law, design = self.name.split("_")
        params = parameters(law, seed)
        bank = {}

        def add(key, x, noise=None):
            y = simulate(x, params)[0]
            if noise is not None:
                y += noise.normal(0, NOISE, y.shape)
            bank[key] = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)[..., None])

        if train_size:
            rng = np.random.default_rng([1_553_011, seed])
            add("train", calibration(rng, train_size, design), rng)
        rng = np.random.default_rng([1_553_013, seed if case_seed is None else case_seed])
        add("id", calibration(rng, eval_size, design))
        for key in DESIGNS:
            add(key, calibration(rng, eval_size, key))
        add("wide", calibration(rng, eval_size, "cross", 24))
        x = samples(rng, eval_size, 16, 0.28, 0.48)
        x[:, 0, :2] /= HALF
        short = x.copy()
        short[..., 5] = np.arccos(rng.uniform(0.12, 0.18, short.shape[:2])) / HALF
        nominal = x.copy()
        nominal[..., 5] = 1
        add("nominal", nominal)
        for label, data in (("small", short), ("large", x)):
            for n in (2, 4, 8, 16):
                add(label + str(n), data[:, :n])
            repeat = data[:, : self.length].copy()
            repeat[:, :-1, 3] = data[:, :1, 3]
            repeat[:, -1, 3] = 1 - repeat[:, 0, 3]
            repeat[:, -1, 4:] = [0.5, 1]
            add(label + "_repeat", repeat)
        return bank


@contextmanager
def installed():
    jobs = {
        name: Interference(name, "paths", 6, 1, "large8", "terminal", 1.0)
        for name in (f"interference_{law}_{d}" for law in LAWS for d in DESIGNS)
    }
    with (
        patch.dict(TASKS, jobs, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
