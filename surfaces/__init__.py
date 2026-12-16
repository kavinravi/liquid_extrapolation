"""Random smooth sensors for testing extrapolation to a finer time grid."""

from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import feature
from evidence import LENGTHS, SPLITS
from harness import TASKS
from pivot import Pivot
from signed import G, H0, Odd, Scalar, Signed


@lru_cache(maxsize=256)
def system(seed):
    draws = np.random.default_rng([36000, seed]).random(8)
    a, b, c, d, e, f, r, p = draws
    shape = (0.45 + 0.95 * a, 0.5 + b, 3 * c - 1.5, np.pi * (2 * d - 1), e - 0.5, f - 0.5)
    norm = rms(shape, 64)
    if abs(norm - rms(shape, 96)) > 1e-12 or norm < 1e-8:
        raise ValueError("Unresolved sensor norm")
    return (*shape, norm), 0.4 * 10**r, 0.44 + 0.12 * p


def field(shape, u, v):
    a, b, c, d, e, f, norm = shape
    return (
        np.sin(np.pi * b * v) * np.cos(np.pi * a * u + c * v**2 + d)
        + e * v
        + f * u * (5 * v**2 - 3) * v / 2
    ) / norm


def rms(shape, order):
    x, w = np.polynomial.legendre.leggauss(order)
    return np.sqrt(w @ (field((*shape, 1), x[:, None], x) ** 2) @ w / 4)


def readings(h, rate, flips, toss, amount):
    change = flips < -0.5 * np.expm1(-rate * h)
    change[:, 0] = flips[:, 0] < 0.5
    y = np.cumprod(1 - 2 * change, axis=1, dtype=np.int8)
    key = np.where(toss < 0.5 + 0.5 * y * np.tanh(amount), 1, -1).astype(np.int8)
    return key, y


def generate(seed, count, split):
    shape, rate, p = system(seed)
    i = SPLITS.index(split)
    n = LENGTHS[i]
    rng = np.random.default_rng([36017, seed, i])
    if split in ("train", "id", "long"):
        dt = np.broadcast_to(H0 * (1 + rng.permutation(count)[:, None] % 2), (count, n))
    elif split == "uneven":
        dt = np.exp(rng.uniform(-2, 2, (count, n)))
        dt /= dt.sum(1, keepdims=True)
    else:
        dt = np.full((count, n), 0.25 if split == "coarse" else 1 / n)
    dt = dt.astype(np.float32).astype(float)
    flips = rng.random((count, n))
    draws = rng.random((3, count, n))
    u, v = 2 * draws[:2] - 1
    amount = G * np.sqrt(H0) * (dt / H0) ** p * field(shape, u, v)
    key, y = readings(dt, rate, flips, draws[2], amount)
    x = np.stack((key, np.log(dt / H0), np.sqrt(dt), key * np.sqrt(dt), u, v, dt), -1)
    return x.astype(np.float32), y, draws, flips


def posterior(seed, x):
    shape, rate, p = system(seed)
    key, _, _, _, u, v, h = x.astype(float).transpose(2, 0, 1)
    y = key * G * np.sqrt(H0) * (h / H0) ** p * field(shape, u, v)
    state = 0.0
    for j in range(y.shape[1]):
        state = y[:, j] = np.tanh(y[:, j] + np.arctanh(np.exp(-rate * h[:, j]) * state))
    return y


class Surface(feature.Pair):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed is not None:
            raise ValueError("One system per training seed. Use case_seed=null.")
        bank = {}
        for split in SPLITS:
            n = train_size if split == "train" else eval_size
            if n:
                x, y, _, _ = generate(seed, n, split)
                if split != "train":
                    y = posterior(seed, x)
                bank[split] = torch.from_numpy(x), torch.from_numpy(y[..., None].astype(np.float32))
        return bank


@contextmanager
def installed():
    task = Surface("surfaces_random", "paths", 7, 1, "weak", "terminal")
    with feature.installed(), patch.dict(TASKS, {task.name: task}, clear=True):
        yield


def anchor(p, rule):
    if rule == "rms":
        return (3 / (1 + 2 ** (2 * p))) ** 0.5
    return 2 ** ((0.5 - p) * rule)


class Scaled(Odd):
    def __init__(self, scale):
        super().__init__(False)
        self.multiplier = scale
        with torch.no_grad():
            self.weight.div_(scale)

    def forward(self, x):
        return super().forward(x) * self.multiplier * anchor(self.power(), "rms")


class Antisymmetric(nn.Module):
    kind = "odd"
    power = Odd.power

    def __init__(self, width, beta, fixed):
        super().__init__()
        self.beta = beta
        if not fixed:
            self.exponent = nn.Parameter(torch.zeros(()))
        self.network = nn.Sequential(
            nn.Linear(2, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1, bias=False),
        )

    def forward(self, x):
        u, v = x.unbind(-1)
        z = self.network(3 * x) - self.network(3 * torch.stack((u, -v), -1))
        return 0.5 * z * anchor(self.power(), self.beta)


def model(task, width, *, rule="scalar", beta=0, strength=1, fixed=False, scale=1, mlp=False):
    if (
        not isinstance(task, Surface)
        or type(fixed) is not bool
        or type(mlp) is not bool
        or type(beta) is bool
        or beta not in (0, 0.5, 2 / 3, 1, "rms")
        or type(strength) is bool
        or strength not in (0, 1, "learn")
        or type(scale) is not int
        or scale not in (1, 4)
        or (fixed and beta)
        or (mlp and scale != 1)
        or rule not in ("scalar", "feedback", "liquid", "gru")
        or (rule != "scalar" and (mlp or beta or strength != 1 or scale != 1 or fixed))
    ):
        raise ValueError("Unsupported surface model")
    if rule != "scalar":
        return Signed(width, rule, strength, fixed)
    if not mlp and beta != "rms":
        return Pivot(strength, fixed, beta, scale)
    return SurfaceFilter(width, beta, strength, fixed, scale, mlp)


class SurfaceFilter(Signed):
    def __init__(self, width, beta, strength, fixed, scale, mlp):
        nn.Module.__init__(self)
        self.score = Antisymmetric(width, beta, fixed) if mlp else Scaled(scale)
        self.base = Scalar(strength)
