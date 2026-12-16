"""Matched query grids for controlled systems with and without a second measured channel."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from harness import TASKS, evaluation
from harness.tasks import Task
from src.tasks import DIMS
from study.models import CLOCK
from study.run import metrics

LAWS = ("lag", "valve", "exchange", "spring")
VIEWS = ("hidden", "visible")
DESIGNS = tuple(f"{k}_{v}" for k in LAWS for v in VIEWS) + (
    "lag_direct",
    "valve_direct",
)
NODES, WEIGHTS = np.polynomial.legendre.leggauss(10)


def coefficients(law, seed):
    rng = np.random.default_rng([68301, seed])
    if law == "spring":
        return rng.uniform(1.6, 2.8), rng.uniform(0.25, 0.55)
    return rng.uniform(1.3, 3.2), rng.uniform(1.1, 2.9)


def advance(law, y, z, u, m, t, a, b):
    """Hold u and m fixed. Return the new reading and the second physical coordinate."""
    x, r = y - u, z - u
    if law == "spring":
        w = np.sqrt(1 - b**2)
        d = np.exp(-b * a * t)
        c, s = np.cos(w * a * t), np.sin(w * a * t) / w
        return u + d * (x * c + (b * x + z) * s), d * (z * c - (x + b * z) * s)
    if law == "exchange":
        f = a * (0.35 + 1.3 * m)
        p = (f + 1.5 * b) / 2
        q = np.sqrt(p**2 - b * f)
        c, s = np.exp(-p * t) * np.cosh(q * t), np.exp(-p * t) * np.sinh(q * t) / q
        return u + c * x + s * ((p - b) * x + b * r), u + c * r + s * (
            b * x / 2 + (b - p) * r
        )
    if law == "lag":
        # Stable at coincident poles, including the exact repeated-pole case.
        v = (b - a) * t
        diff = np.expm1(v) / np.where(v == 0, 1, v)
        return u + np.exp(-b * t) * (
            x + b * t * r * np.where(v == 0, 1, diff)
        ), u + np.exp(-a * t) * r
    if law != "valve":
        raise ValueError(law)
    rate = a * (1 + 0.8 * u)

    def deviation(s):
        return r * np.exp(-rate * s) / (1 - 0.8 * a * r * np.expm1(-rate * s) / rate)

    # The actuator is analytic. Integrate its contribution to the sensor's linear filter.
    area = sum(
        w * np.exp(-b * t * (1 - v) / 2) * deviation(t * (1 + v) / 2)
        for v, w in zip(NODES, WEIGHTS, strict=True)
    )
    return u + np.exp(-b * t) * x + b * t * area / 2, u + deviation(t)


def simulate(law, view, seed, u, m, dt):
    a, b = coefficients(law, seed)
    y = z = np.zeros(len(u))
    past = []
    for drive, mode, t in zip(u.T, m.T, dt.T, strict=True):
        y, z = advance(law, y, z, drive, mode, t, a, b)
        past.append((y, z) if view == "visible" else (z if view == "direct" else y,))
    target = np.asarray(past, dtype=np.float32).transpose(2, 0, 1).copy()
    commands = (u, m, dt) if law == "exchange" else (u, dt)
    previous = np.roll(target, 1, axis=1)
    previous[:, 0] = 0
    x = np.concatenate((previous, np.stack(commands, axis=-1)), -1).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(target)


class Plant(Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        _, law, view = self.name.split("_")

        def draw(stream, s, n):
            gen = np.random.default_rng([stream, s])
            size = (n, self.length)
            u = gen.uniform(-1, 1, size).astype("f").astype(float)
            m = gen.integers(0, 2, size).astype(float)
            return u, m, gen.random(size), gen

        def build(u, m, dt):
            return simulate(law, view, seed, u, m, dt.astype("f").astype(float))

        bank = {}
        if train_size:
            u, m, p, _ = draw(68302, seed, train_size)
            bank["train"] = build(u, m, 0.175 + 0.15 * p)
        u, m, p, gen = draw(68303, seed if case_seed is None else case_seed, eval_size)
        bank["id"] = build(u, m, 0.175 + 0.15 * p)
        bank["mild"] = build(u, m, 0.41 + 0.08 * p)
        dt = (0.56 + 0.08 * p).astype("f").astype(float)
        bank["longer"] = build(u, m, dt)
        for key, t in (
            ("equal", dt / 2),
            ("uneven", dt * gen.choice([0.125, 0.875], dt.shape)),
        ):
            steps = np.stack((t, dt - t), axis=2).reshape(len(dt), -1)
            x, y = build(u.repeat(2, 1), m.repeat(2, 1), steps)
            torch.testing.assert_close(
                y[:, 1::2], bank["longer"][1], rtol=2e-6, atol=3e-7
            )
            bank[key] = x, y
        return bank


def scores(pred, y, path):
    ans = metrics(pred, y, path)
    ends = slice(1, None, 2) if y.shape[1] == 48 else slice(None)
    target = y[:, ends, 0].double()
    error = path[:, ends, 0].double() - target
    ans["signal"] = error.square().mean().sqrt().item()
    ans["scale"] = target.square().mean().sqrt().item()
    ans["signal_one"] = (pred[:, ends, 0] - target).square().mean().sqrt().item()
    return ans


@contextmanager
def installed():
    tasks = {}
    for design in DESIGNS:
        n = "plant_" + design
        obs = 2 if design.endswith("visible") else 1
        inputs = obs + 2 + int(design.startswith("exchange_"))
        tasks[n] = Plant(n, "core", inputs, obs, "longer", "rollout", 0.25)
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {k: (t.input_dim, t.output_dim) for k, t in tasks.items()}),
        patch.dict(CLOCK, {k: t.dt_scale for k, t in tasks.items()}),
        patch.object(evaluation, "core_metrics", scores),
    ):
        yield
