"""Observed transitions in two-dimensional periodic dynamics with unseen durations."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from extension import paths
from harness import TASKS, Task

FAMILIES = ("plus", "minus", "moving", "two")
DESIGNS = ("half", "quarter", "pair", "spread")
SPLITS = ("train", "id", "short", "tiny", "gap", "long")
TAU = 2 * np.pi
MODES = np.arange(1, 5)
SCALE = 10.0


def system(seed, family):
    rng = np.random.default_rng([44101, seed])
    phase = rng.uniform(0, TAU, (3, 4))
    amplitude = np.array(
        [
            [0.030, 0.009, 0.003, 0.0],
            [0.070, 0.016, 0.004, 0.0],
            [0.042, 0.024, 0.003, 0.011 if family == "two" else 0.0],
        ]
    )
    if family == "minus":
        amplitude[2, 1] *= -1
    amplitude *= rng.uniform(0.85, 1.15, amplitude.shape)
    weights = amplitude[..., None] * np.stack((np.cos(phase), np.sin(phase)), axis=-1)
    pars = rng.uniform([-0.08, -0.15, -0.15, 0.5], [0.08, 0.15, 0.15, 1.35])
    if family in ("plus", "minus"):
        pars[:] = 0
    return weights, pars, 2 if family == "two" else 1


def exact(state, dt, law):
    (a, b, c), (offset, beta, gamma, rate), order = law
    x, y = state.astype(float).T
    dt = dt.astype(float)

    def wave(coef, x):
        p = TAU * x[:, None] * MODES
        return (np.cos(p) * coef[:, 0] + np.sin(p) * coef[:, 1]).sum(1)

    y1 = y + wave(a, x)
    u = x + wave(b, y1)
    v = y1 + wave(c, u)
    if rate:
        angle = order * np.pi * v
        cos, sin = np.cos(angle), np.sin(angle)
        e = np.exp(-rate * dt)
        diff = np.arctan2((e - 1) * sin * cos, cos * cos + e * sin * sin)
        dv = diff / (order * np.pi)
        cosine = dt + np.log(cos * cos + (e * sin) ** 2) / rate
        sine = -2 * diff / rate
        du = dt * (1 + offset) + beta * cosine + gamma * sine
        dy1 = dv + wave(c, u) - wave(c, u + du)
    else:
        du = dt
        phase = TAU * u[:, None] * MODES
        shift = dt[:, None] * MODES
        step = TAU * (shift - np.rint(shift))
        dy1 = (
            (np.cos(phase) - np.cos(phase + step)) * c[:, 0]
            + (np.sin(phase) - np.sin(phase + step)) * c[:, 1]
        ).sum(1)
    dx = du + wave(b, y1) - wave(b, y1 + dy1)
    dy = dy1 + wave(a, x) - wave(a, x + dx)
    out = np.stack((dx - dt, dy), axis=-1)
    if rate == 0:
        out[dt == np.rint(dt)] = 0
    return out


def spacing(design, split, selector, rng):
    if split == "tiny":
        return np.full_like(selector, 1 / 128)
    if split in ("short", "gap", "long"):
        lo = np.float32(("short", "gap", "long").index(split))
        hi = np.float32(lo + 1)
        return np.clip(selector + lo, np.nextafter(lo, hi), np.nextafter(hi, lo))
    h = np.ones_like(selector)
    group = np.argsort(selector)[len(h) // 2 :]
    if design == "spread":
        h[group] += (np.arange(len(group)) + rng.random(len(group))) / len(group)
        h[group] = np.clip(
            h[group],
            np.nextafter(np.float32(1), np.float32(2)),
            np.nextafter(np.float32(2), np.float32(1)),
        )
    elif design == "pair":
        h[group[::2]] = 1.25
        h[group[1::2]] = 1.0625
    else:
        h[group] = 1.5 if design == "half" else 1.25
    return h


def generate(seed, family, design, split, size, length):
    rng = np.random.default_rng([44107, seed, SPLITS.index(split)])
    draw = rng.random((size * length, 6))
    h = spacing(design, split, draw[:, 2], rng)
    u = np.where(draw[:, 5] < 0.5, h, draw[:, 3])
    w = (3 - u) * draw[:, 4]
    x = np.column_stack((draw[:, :2], u, w, h)).astype(np.float32)
    y = np.zeros((len(x), 4), dtype=np.float32)
    y[:, :2] = SCALE * exact(x[:, :2], x[:, -1], system(seed, family))
    return torch.from_numpy(x.reshape(size, length, 5)), torch.from_numpy(
        y.reshape(size, length, 4)
    )


class OrbitTask(Task):
    @property
    def length(self):
        return 8

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed is not None and case_seed != seed:
            raise ValueError("Use the same system seed for train and evaluation")
        _, family, design = self.name.split("_")
        return {
            k: generate(
                seed, family, design, k, train_size if k == "train" else eval_size, self.length
            )
            for k in SPLITS
            if k != "train" or train_size
        }


def summarize(predictions, targets):
    scores = {}
    for name, y in targets.items():
        pred = predictions[name]
        if np.any(pred[..., 2:]) or np.any(y[..., 2:]):
            raise ValueError("Composition term is restricted to training")
        error = (pred[..., :2].astype(float) - y[..., :2]) / SCALE
        scores[name] = dict(
            rmse=np.sqrt(np.mean(error**2)),
            zero=np.sqrt(np.mean((y[..., :2].astype(float) / SCALE) ** 2)),
            peak=np.max(abs(error)),
        )
    return scores


@contextmanager
def installed():
    tasks = {
        n: OrbitTask(n, "paths", 5, 4, "short", "rmse")
        for f in FAMILIES
        for d in DESIGNS
        for n in [f"orbits_{f}_{d}"]
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
