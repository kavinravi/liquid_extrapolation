"""Choose an input from two complementary readings before either response crosses."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from scipy.special import gammainc
import torch
from torch import nn

from extension import paths
from harness import TASKS
from harness.storage import require
from harness.tasks import Task
from scripts.crossover import LAWS, NOISE
from src.tasks import DIMS
from study.models import CLOCK, Hybrid, Relaxation


GROUPS = ("usual", "half", "double", "shift", "novel")
STUDIES = {"joint_a": range(130834, 130850), "joint_b": range(131475, 131491)}
TASK_NAMES = ("joint_levels", "joint_slope")
CORE = ("swiglu", "liquid", "gru", "affine")
EXTRA = ("cfc", "delta", "liquid_both", "mlp")
SCALE = 20.0
TIMES = (0.30, 0.40, 0.375, 0.80)


def device(law, slow, fast, cross, novel=False, train=False):
    """Return noiseless common response and the earlier and requested contrasts."""
    k, d = LAWS[law]
    times = np.asarray(TIMES[:3] if train else TIMES)
    age = np.column_stack([np.broadcast_to(times, (len(slow), len(times))), cross]) - d

    def step(rate):
        x = rate[:, None] * age
        return x**k / (1 + x**k) if novel else gammainc(k, x)

    s, f = step(slow), step(fast)
    gain = s[:, -1:] / f[:, -1:]
    s, f = s[:, :-1], f[:, :-1]
    flip = gain * f - s
    scale = flip[:, 1:2] / (f[:, 1:2] - s[:, 1:2])
    stable = scale * (f - s)
    require(
        (flip[:, :3] > 0).all()
        and (stable > 0).all()
        and (scale < gain).all()
        and (train or (flip[:, -1] < 0).all()),
        "Wrong hidden preference",
    )
    np.testing.assert_allclose(flip[:, 1], stable[:, 1], atol=1e-14, rtol=0)
    stable[:, 1] = flip[:, 1]
    return (
        (gain[:, 0] * f[:, 1] + s[:, 1], flip),
        (scale[:, 0] * (f[:, 1] + s[:, 1]), stable),
    )


def population(seed, n, kind="usual", train=False):
    require(
        n > 0
        and kind in ("usual", "shift", "novel")
        and (not train or kind == "usual"),
        "Invalid population",
    )
    rng = np.random.default_rng(
        [970111 if train else 970112 + int(kind == "shift"), seed]
    )
    bounds = (
        ((0.8, 1.1), (4.6, 5.4), (0.57, 0.67))
        if kind == "shift"
        else ((1.1, 2.0), (2.8, 4.6), (0.43, 0.57))
    )
    params = [rng.uniform(a, b, n) for a, b in bounds]
    noise = rng.normal(scale=NOISE, size=(n, 2))
    if train:
        design = rng.integers(0, 8, n)
        wiring = rng.choice([-1.0, 1.0], n)
        observations = np.empty((n, 2))
        truth = np.empty((n, 3))
    rows = []
    for j, law in enumerate(LAWS):
        for i, (common, level) in enumerate(
            device(law, *params, novel=kind == "novel", train=train)
        ):
            if train:
                mask = design == 2 * j + i
                truth[mask] = wiring[mask, None] * level[mask]
                observations[mask, 0] = common[mask]
                observations[mask, 1] = truth[mask, 1]
            else:
                for sign in (1.0, -1.0):
                    rows.append(
                        (
                            np.column_stack([common, sign * level[:, 1]]) + noise,
                            sign * level,
                        )
                    )
    if train:
        return observations + noise, truth
    return tuple(np.concatenate(q) for q in zip(*rows, strict=True))


def encode(pair, labels, slope, late=False, scale=1.0):
    x = np.empty((len(labels), 2, 3), dtype="f")
    x[:, :, 0] = scale * pair * np.array([1.0, SCALE])
    x[:, :, 1] = [0.0, 1.0]
    x[:, :, 2] = [0.40, 0.80 if late else 0.40]
    y = np.zeros_like(x)
    target = labels[:, :3].copy()
    if late:
        target[:, 2] = labels[:, 3]
    elif slope:
        target[:, 2] = 4 * (labels[:, 1] - labels[:, 2])
    y[:, 1] = target * (scale * SCALE)
    return torch.from_numpy(x), torch.from_numpy(y)


class Joint(Task):
    @property
    def length(self):
        return 2

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        require(
            eval_size == 4 or (eval_size >= 16 and eval_size % 16 == 0),
            "Require complete quartets",
        )
        n = max(1, eval_size // 16)
        k = seed if case_seed is None else case_seed
        slope = self.name == "joint_slope"
        base = population(k, n)
        bank = {"id": encode(*base, slope)}
        for g in GROUPS:
            data = population(k, n, g) if g in ("shift", "novel") else base
            bank[g] = encode(
                *data, slope, True, {"half": 0.5, "double": 2.0}.get(g, 1.0)
            )
        if train_size:
            bank["train"] = encode(*population(seed, train_size, train=True), slope)
        return bank


def summarize(raw, targets):
    def last(a):
        return a[:, 1].astype(float) / SCALE

    p = last(raw["id"])
    y = last(targets["id"])
    scores = {
        "id": dict(
            rmse=np.sqrt(np.mean((p[:, 1] - y[:, 1]) ** 2)),
            zero=np.sqrt(np.mean(y[:, 1] ** 2)),
            error=np.mean(0.5 * (1 - np.sign(p[:, 1]) * np.sign(y[:, 1]))),
        )
    }
    for g in GROUPS:
        p, y = last(raw[g]), last(targets[g])
        require(len(p) % 16 == 0 and (y != 0).all(), "Incomplete matched panel")
        wrong = 0.5 * (1 - np.sign(p) * np.sign(y))
        short, _, long = wrong.T
        either = 1 - (1 - short) * (1 - long)
        flip, stable = either.reshape(4, 2, 2, -1).mean((0, 2, 3))
        err = long.reshape(4, 2, 2, -1)
        scores[g] = dict(
            short=short.mean(),
            error=long.mean(),
            either_flip=flip,
            either_stable=stable,
            regret=(long * np.abs(y[:, 2])).mean(),
            rmse=np.sqrt(np.mean((p[:, 2] - y[:, 2]) ** 2)),
            ties=np.mean(p[:, 2] == 0),
            **{name: err[j].mean() for j, name in enumerate(LAWS)},
        )
    return scores


@contextmanager
def installed():
    tasks = {n: Joint(n, "paths", 3, 3, "usual", "error", 0.4) for n in TASK_NAMES}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (3, 3) for n in tasks}),
        patch.dict(CLOCK, {n: 0.4 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


class Predictor(nn.Module):
    def __init__(self, task, width, *, arm, mode):
        super().__init__()
        require(
            (arm in CORE and mode in ("plain", "odd", "local"))
            or (arm in EXTRA and mode == "odd"),
            "Unknown comparator",
        )
        self.mode = mode
        self.slope = task.name == "joint_slope"
        self.dense = arm == "mlp"
        if self.dense:
            h = round(4.375 * width)
            self.net = nn.Sequential(
                nn.Linear(4, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 3)
            )
        else:
            self.net = Hybrid(
                task.name,
                arm.removesuffix("_both"),
                width,
                placement="both" if arm.endswith("_both") else "last",
            )
            self.net.regression = False
            if mode == "local":
                for b in (self.net.first, self.net.last):
                    del b.qkv, b.out, b.attn_norm

    def forecast(self, x):
        if self.dense:
            prior = nn.functional.pad(x[:, :-1, :1], (0, 0, 1, 0))
            return self.net(torch.cat((x, prior), -1))
        if self.mode != "local":
            return self.net(x)
        z = self.net.embed(x)
        z = z + self.net.first.sub(self.net.first.sub_norm(z))
        h = self.net.last.sub_norm(z)
        f = self.net.last.sub
        if isinstance(f, nn.GRU):
            h = f(h)[0]
        elif isinstance(f, Relaxation):
            h = f(h, torch.ones_like(x[..., :1]))
        else:
            h = f(h)
        return self.net.head(z + h)

    def forward(self, x):
        signal, seen, request = x.split(1, dim=-1)
        step = torch.full_like(seen, 0.4)
        inputs = torch.cat((signal, seen, step), -1)
        if self.mode != "plain":
            other = torch.cat((signal * (1 - 2 * seen), seen, step), -1)
            a, b = self.forecast(torch.cat((inputs, other), 0)).chunk(2, 0)
            y = (a - b) * 0.5
        else:
            y = self.forecast(inputs)
        short, last, aux = y.split(1, dim=-1)
        extended = last + 4 * aux if self.slope else last + 16 * (last - aux)
        return (
            torch.cat((short, last, torch.where(request > 0.4, extended, aux)), -1)
            * seen
        )
