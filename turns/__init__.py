"""One scalar sensor, a timing ambiguity and a hidden direction of rotation."""

from contextlib import contextmanager
from itertools import product
from unittest.mock import patch

import numpy as np
import torch

from extension import paths
from harness import TASKS, Task

FAMILIES = ("rigid", "twist", "decay")
WORLDS = ("p0", "m0", "p1", "m1")
ORDERS = ("hidden", "shown")
SCHEDULES = ("grid", "stagger")
SPLITS = ("train", "id", "short", "order", "clock", "gap", "random", "repeat", "chain", "fine")
TAU = 2 * np.pi


def system(seed, family, world):
    if family not in FAMILIES or world not in WORLDS:
        raise ValueError("Unknown motion")
    rng = np.random.default_rng([47011, seed])
    a, b, c, d, e = rng.uniform([0.76, 0.65, 0.39, 0.47, 0.32], [1.05, 0.88, 0.56, 0.55, 0.42])
    c, e = np.array([c, e]) * rng.choice([-1, 1], size=2)
    return (
        a,
        b,
        c if family == "twist" else 0.0,
        d if family == "decay" else 0.0,
        e if family == "decay" else 0.0,
        1 if world[0] == "p" else -1,
        int(world[1]),
    )


def simulate(inputs, law):
    a, b, c, d, e, sign, wind = law
    z, y, x = inputs[:, 0, :3].T.astype(float)
    out = []
    for cmd, t in inputs[:, :, -2:].astype(float).transpose(1, 2, 0):
        # Reducing only the extra turns makes indistinguishable data bit-identical.
        v = (y + 1j * z) * np.exp((-((d + e * x) ** 2) + 1j * sign * (a + c * x)) * t)
        w = (x + 1j * y) * np.exp(1j * (b * t + wind * TAU * (t - np.rint(t))))
        is_b = cmd == 1
        x, y, z = (
            np.where(is_b, w.real, x),
            np.where(is_b, w.imag, v.real),
            np.where(is_b, z, v.imag),
        )
        out.append(x)
    return np.stack(out, 1)[..., None]


def times(rng, n, length, schedule):
    u = rng.random((n, length))
    if schedule == "short":
        return 0.125 + 0.75 * u
    if schedule == "gap":
        return 1 + 2 * u
    # Shuffle each command's times separately. Exact moments when 12 divides n.
    u = (u.argsort(axis=0).argsort(axis=0) + 0.5) / n
    if schedule == "grid":
        return np.select((u < 0.25, u < 0.75), (1.0, 2.0), 3.0)
    if schedule == "stagger":
        return np.select((u < 1 / 6, u < 0.5, u < 5 / 6), (1.0, 1.5, 2.5), 3.0)
    raise ValueError(schedule)


def generate(seed, order, schedule, split, n):
    if order not in ORDERS or schedule not in SCHEDULES:
        raise ValueError("Unknown training design")
    # Pair common test records across schedules and order changes.
    source = {"clock": "short", "order": "id", "fine": "short"}.get(split, split)
    rng = np.random.default_rng([47017, seed, SPLITS.index(source)])
    start = rng.normal(size=(n, 3))
    start /= np.linalg.norm(start, axis=1, keepdims=True)
    length = 32 if split in ("chain", "repeat") else 4
    if split not in ("train", "id", "order", "repeat"):
        schedule = "gap" if split == "gap" else "short"
    t = times(rng, n, length, schedule)
    # Input columns before reordering belong to B0, B1, A0, A1 in each block.
    commands = np.broadcast_to(np.tile([1, 1, 0, 0], length // 4), t.shape)
    if split in ("random", "chain"):
        idx = rng.random((n, length // 4, 4)).argsort(axis=2)
        idx = (idx + np.arange(0, length, 4)[None, :, None]).reshape(t.shape)
        commands, t = (np.take_along_axis(v, idx, 1) for v in (commands, t))
    elif split not in ("train", "id", "clock") or order == "shown":
        idx = np.arange(length).reshape(-1, 4)[:, [0, 2, 1, 3]].ravel()
        commands, t = commands[:, idx], t[:, idx]
    if split == "fine":
        commands, t = np.repeat(commands, 8, axis=1), np.repeat(t / 8, 8, axis=1)
    x = np.zeros((*t.shape, 5), np.float32)
    x[:, 0, :3] = start
    x[..., 3] = commands
    x[..., 4] = t
    return x


class TurnTask(Task):
    @property
    def length(self):
        return 4

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed is not None and case_seed != seed:
            raise ValueError("The calibration and the command law must share a seed")
        _, family, world, order, schedule = self.name.split("_")
        law = system(seed, family, world)
        bank = {}
        for split in SPLITS:
            n = train_size if split == "train" else eval_size
            if n:
                x = generate(seed, order, schedule, split, n)
                y = simulate(x, law).astype(np.float32)
                bank[split] = torch.from_numpy(x), torch.from_numpy(y)
        return bank


def summarize(predictions, targets):
    result = {}
    for k, y in targets.items():
        err = predictions[k].astype(float) - y
        result[k] = dict(
            rmse=np.sqrt(np.mean(err**2)),
            zero=np.sqrt(np.mean(y.astype(float) ** 2)),
            final_rmse=np.sqrt(np.mean(err[:, -1] ** 2)),
            peak=np.max(abs(err)),
        )
    if "fine" in targets:
        fine = predictions["fine"][:, 7::8].astype(float)
        result["fine"].update(
            aligned=np.sqrt(np.mean((fine - targets["short"]) ** 2)),
            consistency=np.sqrt(np.mean((fine - predictions["short"]) ** 2)),
        )
    return result


@contextmanager
def installed():
    tasks = {
        name: TurnTask(name, "paths", 5, 1, "short", "rmse")
        for parts in product(FAMILIES, WORLDS, ORDERS, SCHEDULES)
        for name in ["turns_" + "_".join(parts)]
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
