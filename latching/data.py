"""A calibrated position follower with finite travel inside a moving interval."""

import numpy as np
import torch

from harness.storage import require
from harness.tasks import Task

LENGTH = 12
TASK_NAMES = ("peak_slide", "peak_drag")
# (registers, repetitions of every lower event, disturbance of one normalized channel)
TESTS = {"four": (4, 43, 1 / 32), "eight": (8, 110, 1 / 64)}


def system(seed):
    rng = np.random.default_rng([160001, seed])
    angle = rng.uniform(-0.85, 0.85)
    basis = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    return basis, rng.uniform(1.1, 1.55), rng.uniform(0.4, 0.8), rng.uniform(0.55, 1.75)


def encode(x, u, m, dt, basis, noise=0.0):
    sensors = np.stack([x, u], axis=-1) @ basis
    a, b, _ = sensors.shape
    return np.concatenate(
        [
            sensors,
            m[..., None],
            np.broadcast_to(noise, (a, b))[..., None],
            dt[..., None],
        ],
        axis=2,
    ).astype("f")


def simulate(v, params, drag):
    basis, k, slope, bend = params
    command = np.clip(v[..., :2].astype(float) @ basis[0], -1, 1)
    speed = k + slope * v[..., 2].astype(float)
    q = np.exp(-0.5 * speed * v[..., 4])
    y = np.zeros_like(command)
    h = 0.0
    for j, (x, r) in enumerate(zip(command.T, q.T, strict=True)):
        goal = np.clip(h, x, x + 1)
        gap = h - goal
        # Outside the strip d'=-speed*d*(1 + bend*sqrt(d)) on Drag.
        gain = 1 + bend * np.sqrt(np.abs(gap)) * (1 - r) if drag else 1.0
        h = goal + gap * (r / gain) ** 2
        y[:, j] = h
    return y[..., None].astype("f")


def ordinary(rng, n, length, basis):
    shape = (n, length)
    x, u = rng.uniform(-1, 1, (2, *shape))
    rest = rng.random(shape) < 0.18
    x[rest] = u[rest] = 0.0
    return encode(x, u, rng.integers(2, size=shape), rng.uniform(0.3, 1, shape), basis)


def probes(spec, basis):
    d, repeats, radius = spec
    m = d + 1
    levels = np.arange(m + 1) / m
    # In each pair the command after initialization is the sole difference.
    codes = []
    for j in range(1, m + 1):
        suffix = np.repeat(np.maximum(np.arange(j - 1, j - m - 1, -1), 0), repeats)
        for first in (j, j - 1):
            codes.append(np.r_[first, suffix])
    ix = np.stack(codes)
    q = levels[ix]
    x = np.column_stack((np.zeros(len(q)), q))
    # Mirror with a unit command to initialize the high state.
    x = np.r_[x, np.column_stack((np.ones(len(q)), -q))]
    u = 0.7 * np.sin(5 * x)
    mode = (np.abs(x) > 0.6).astype(float)
    v = encode(x, u, mode, np.full_like(x, 16), basis)
    out = np.tile(v, (3, 1, 1))
    out[len(v) : 2 * len(v), -1, 3] = radius
    out[2 * len(v) :, -1, 3] = -radius
    return out


def ideal(spec):
    d, _, _ = spec
    j = np.arange(1, d + 2)
    y = np.stack((j, j - 1), 1).ravel() / (d + 1)
    return np.r_[y, 1 - y]


class Peak(Task):
    @property
    def length(self):
        return LENGTH

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        params = system(seed)
        basis = params[0]
        rng = np.random.default_rng([160002, seed if case_seed is None else case_seed])
        x = ordinary(rng, eval_size, LENGTH, basis)
        bank = dict(id=x)
        for k, n in (("twice", 2), ("long", 16)):
            y = x.copy()
            y[..., 4] *= n
            bank[k] = y
        bank["history"] = ordinary(rng, eval_size, 4 * LENGTH, basis)
        for k, spec in TESTS.items():
            bank[k] = probes(spec, basis)
        if train_size:
            bank["train"] = ordinary(
                np.random.default_rng([160003, seed]), train_size, LENGTH, basis
            )
        return {
            k: (
                torch.from_numpy(v),
                torch.from_numpy(simulate(v, params, self.name == "peak_drag")),
            )
            for k, v in bank.items()
        }


def rms(y):
    return float(np.mean(y * y) ** 0.5)


def summarize(raw, targets):
    results = {}
    for k, y in targets.items():
        p = raw[k].astype(float)
        err = p - y
        r = results[k] = dict(
            rmse=rms(err),
            zero=rms(y),
            worst=float(np.abs(err).max()),
            terminal=rms(err[:, -1]),
        )
        if k in TESTS:
            spec = TESTS[k]
            v = ideal(spec)
            truth = y[:, -1, 0].reshape(3, -1)
            require(np.max(np.abs(truth - v)) < 2e-6, "Pulse failed to settle")
            clean, positive, negative = p[:, -1, 0].reshape(3, -1)
            require(
                np.all(positive >= clean - 2e-5)
                and np.all(negative <= clean + 2e-5)
                and np.allclose(positive + negative, 2 * clean, atol=1e-5, rtol=1e-5),
                "Nonlinear noise response",
            )
            a = np.abs(clean - v)
            b = np.maximum(np.abs(positive - v), np.abs(negative - v))
            r.update(
                clean=float(a.max()),
                robust=float(b.max()),
                rising=float(b[: len(v) // 2].max()),
                falling=float(b[len(v) // 2 :].max()),
                mean_absolute=float(b.mean()),
                sensitivity=float(np.max(positive - negative) / (2 * spec[2])),
                separation=float(np.min(np.abs(clean[::2] - clean[1::2]))),
            )
        else:
            r["robust"] = r["worst"]
    return results
