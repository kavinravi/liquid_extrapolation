"""Unknown scalar evidence from a pair of raw channels. Inputs are key, u, v, duration."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from evidence import Filtering, LENGTHS, SPLITS
from extension import paths
from harness import TASKS
from innovation import Late
from latent import summarize
from sensor import Table

LAWS = ("correlation", "axes", "wave", "radial")
GAINS = (1.25, -2.25, 0.75, 1.75)
RATE = 2.0


def readings(law, sign, a, z):
    """Return (u,v). In Wave, z contains independent uniforms. Otherwise it contains normals."""
    if law == "wave":
        u, v, t = z
        v = 2 * v - 1
        w = sign * a * np.sqrt(6) * u * np.sin(np.pi * v)
        return np.where(t < 0.5 + 0.5 * np.tanh(w), u, -u), v
    u, v = z
    if law == "radial":
        scale = np.exp(sign * a / 2)
        return scale * u, scale * v
    rho = 2 * sign * a / (1 + np.sqrt(1 + 4 * a * a))
    if law == "correlation":
        return u, rho * u + np.sqrt(1 - rho * rho) * v
    if law == "axes":
        return np.sqrt(1 + rho) * u, np.sqrt(1 - rho) * v
    raise ValueError(law)


def increment(law, u, v, a):
    if law == "correlation":
        return a * u * v
    if law == "axes":
        return a * (u * u - v * v) / 2
    if law == "wave":
        return a * np.sqrt(6) * u * np.sin(np.pi * v)
    if law == "radial":
        return -a + np.sinh(a) * (u * u + v * v) / 2
    raise ValueError(law)


def posterior(law, x):
    data = x.astype(float)
    u, v, h = data[..., 4:].transpose(2, 0, 1)
    a = np.sqrt(h) * (data[..., :4] @ np.asarray(GAINS))
    ll = increment(law, u, v, a)
    result = np.empty_like(ll)
    y = 0.0
    for j in range(x.shape[1]):
        y = np.tanh(ll[:, j] + np.arctanh(np.exp(-RATE * h[:, j]) * y))
        result[:, j] = y
    return result


def generate(law, seed, count, split):
    i = SPLITS.index(split)
    n = LENGTHS[i]
    rng = np.random.default_rng([26521, seed, i, LAWS.index(law)])
    shape = (count, n)
    if split in ("train", "id", "long"):
        dt = rng.uniform(0.04, 0.085, shape)
    elif split == "uneven":
        dt = np.exp(rng.uniform(-2, 2, shape))
        dt /= dt.sum(1, keepdims=True)
    else:
        dt = np.full(shape, 0.25 if split == "coarse" else 1 / n)
    dt = dt.astype(np.float32).astype(float)
    ids = rng.integers(4, size=shape)
    flips = rng.random(shape)
    change = flips < -0.5 * np.expm1(-RATE * dt)
    change[:, 0] = flips[:, 0] < 0.5
    sign = np.cumprod(1 - 2 * change, axis=1, dtype=np.int8)
    z = rng.random((3, *shape)) if law == "wave" else rng.normal(size=(2, *shape))
    a = np.sqrt(dt) * np.asarray(GAINS)[ids]
    u, v = readings(law, sign, a, z)
    x = np.empty((*shape, 7), dtype=np.float32)
    x[..., :4] = np.eye(4)[ids]
    x[..., 4], x[..., 5], x[..., 6] = u, v, dt
    return x, sign, z, flips


class Pair(Filtering):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        law = self.name.removeprefix("feature_")
        bank = {}
        for split in SPLITS:
            train = split == "train"
            if train and not train_size:
                continue
            use = seed if train or case_seed is None else case_seed
            x, sign, _, _ = generate(law, use, train_size if train else eval_size, split)
            y = sign if train else posterior(law, x)
            bank[split] = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)[..., None])
        return bank


@contextmanager
def installed():
    tasks = {"feature_" + s: Pair("feature_" + s, "paths", 7, 1, "weak", "terminal") for s in LAWS}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


class Score(nn.Module):
    def __init__(self, width, kind, square):
        super().__init__()
        if kind not in ("raw", "rotated", "stein"):
            raise ValueError(kind)
        self.kind = kind
        self.square = square
        self.hidden = nn.Linear(2, width)
        self.out = nn.Linear(width, 2 if kind == "stein" else 1)

    def forward(self, x):
        if self.kind == "rotated":
            other = torch.stack((-x[..., 1], x[..., 0]), dim=-1)
            x = torch.stack((x, other, -x, -other), dim=-2)
        z = self.hidden(x)
        s = z.sigmoid()
        value = self.out(z * s)
        if self.kind == "raw":
            return value
        if self.kind == "rotated":
            return value[..., 0, :] - value.mean(-2)
        slope = s * (1 + z * (1 - s))
        derivatives = slope @ (self.out.weight.T * self.hidden.weight)
        if self.square:
            terms = (1 - x * x) * derivatives - 2 * x * value
        else:
            terms = derivatives - x * value
        return terms.sum(-1, keepdim=True)


class Learned(nn.Module):
    def __init__(self, width, rule, kind, square, table):
        super().__init__()
        # Initialize the recurrent module before changing the shape of the observation head.
        self.base = Table(width, "table", rule) if table else Late(width, rule, 0)
        self.score = Score(width, kind, square)

    def forward(self, x):
        obs = self.score(x[..., 4:6])
        h = x[..., -1:]
        return self.base(torch.cat((x[..., :4], obs, h.sqrt() * obs, h), -1))


def model(task, width, *, rule, kind, table=False):
    allowed = (
        ("feedback", "linear")
        if table
        else ("feedback", "linear", "bounded", "disk", "liquid", "gru")
    )
    if not isinstance(task, Pair) or rule not in allowed or type(table) is not bool:
        raise ValueError("Expected paired observations and a supported sublayer")
    return Learned(width, rule, kind, task.name == "feature_wave", table)
