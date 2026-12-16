"""Learn a signed observation law and its time scale from short labelled sequences."""

import math
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import feature
from evidence import LENGTHS, SPLITS
from evidence.models import filter_path
from harness import TASKS
from innovation import Late
from interactions import LogLate

H0, G = 1 / 16, 1.5
SYSTEMS = {
    f"signed_{law}{j}": (law, rate, power)
    for law, rate in (("curve", 0.65), ("mix", 3.25))
    for j, power in enumerate((0.425, 0.5, 0.575))
}


def response(law, u, v):
    if law == "curve":
        return 2 * np.sin(np.pi * v) * np.cos(np.pi * (u + 0.5 * v**2))
    if law == "mix":
        return v * (1 + math.sqrt(5) * (3 * u**2 - 1) / 2 - math.sqrt(7) * u * (5 * v**2 - 3) / 2)
    raise ValueError(law)


def amplitude(h, p):
    return G * math.sqrt(H0) * (h / H0) ** p


def readings(name, dt, draws, flips):
    law, rate, power = SYSTEMS[name]
    change = flips < -0.5 * np.expm1(-rate * dt)
    change[:, 0] = flips[:, 0] < 0.5
    sign = np.cumprod(1 - 2 * change, axis=1, dtype=np.int8)
    # Sample uniform coordinates first. Oddness makes polarity fair conditional on the sign.
    u, v, toss = 2 * draws[0] - 1, 2 * draws[1] - 1, draws[2]
    prob = 0.5 + 0.5 * sign * np.tanh(amplitude(dt, power) * response(law, u, v))
    key = np.where(toss < prob, 1, -1)
    return key, sign, u, v


def generate(name, seed, count, split):
    i = SPLITS.index(split)
    n = LENGTHS[i]
    rng = np.random.default_rng([32933, seed, i, list(SYSTEMS).index(name)])
    shape = count, n
    if split in ("train", "id", "long"):
        h = H0 * (1 + rng.permutation(count) % 2)
        dt = np.broadcast_to(h[:, None], shape)
    elif split == "uneven":
        dt = np.exp(rng.uniform(-2, 2, shape))
        dt /= dt.sum(1, keepdims=True)
    else:
        dt = np.full(shape, 0.25 if split == "coarse" else 1 / n)
    dt = dt.astype(np.float32).astype(float)
    flips = rng.random(shape)
    draws = rng.random((3, *shape))
    key, sign, u, v = readings(name, dt, draws, flips)
    x = np.stack((key, np.log(dt / H0), np.sqrt(dt), key * np.sqrt(dt), u, v, dt), -1)
    return x.astype(np.float32), sign, draws, flips


def posterior(name, x):
    law, rate, power = SYSTEMS[name]
    key, _, _, _, u, v, h = x.astype(float).transpose(2, 0, 1)
    y = key * amplitude(h, power) * response(law, u, v)
    decay = np.exp(-rate * h)
    prev = 0.0
    for i in range(y.shape[1]):
        prev = y[:, i] = np.tanh(y[:, i] + np.arctanh(decay[:, i] * prev))
    return y


@contextmanager
def installed():
    tasks = {k: feature.Pair(k, "paths", 7, 1, "weak", "terminal") for k in SYSTEMS}
    with (
        feature.installed(),
        patch.dict(TASKS, tasks, clear=True),
        patch.object(feature, "generate", generate),
        patch.object(feature, "posterior", posterior),
    ):
        yield


class Odd(nn.Module):
    kind = "odd"

    def __init__(self, fixed):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(9, 4) / 48)
        if not fixed:
            self.exponent = nn.Parameter(torch.zeros(()))
        self.register_buffer(
            "scale", torch.arange(1, 18, 2, dtype=torch.double).sqrt(), persistent=False
        )

    def power(self):
        return 0.5 if not hasattr(self, "exponent") else 0.5 + 0.25 * (4 * self.exponent).tanh()

    def forward(self, x):
        polys = [torch.ones_like(x), x]
        for j in range(2, 9):
            polys.append(((2 * j - 1) * x * polys[-1] - (j - 1) * polys[-2]) / j)
        basis = torch.stack(polys, -1) * self.scale.to(x)
        return ((basis[..., 0, :] @ (2 * self.weight)) * basis[..., 1, 1::2]).sum(-1, keepdim=True)


class Scalar(nn.Module):
    def __init__(self, strength):
        super().__init__()
        self.strength = strength
        init = [0.0]
        if strength == "learn":
            init.append(math.atanh(-0.5) / 4)
        self.table = nn.Parameter(torch.tensor(init))

    def coefficients(self):
        c = self.strength
        if c == "learn":
            c = torch.exp(math.log(4) * (4 * self.table[1]).tanh())
        return 0.05 + F.softplus(8 * self.table[0]), c

    def forward(self, x):
        amount, h = x[..., 5:6], x[..., 6:]
        r, c = self.coefficients()
        if self.strength == 0:
            return filter_path(amount, (-r * h).exp(), "linear")
        t = (0.5 * r * h).tanh().log()
        state = torch.zeros_like(amount[:, 0])
        out = []
        for u, q in zip(amount.unbind(1), t.unbind(1), strict=True):
            state = c * u + 0.5 * (
                torch.logaddexp(state, q - state) - torch.logaddexp(-state, q + state)
            )
            out.append(state)
        return (torch.stack(out, 1) / c).tanh()


class Signed(feature.Learned):
    def __init__(self, width, rule, strength, fixed):
        nn.Module.__init__(self)
        self.score = Odd(fixed)
        if rule == "scalar":
            self.base = Scalar(strength)
        else:
            self.base = (LogLate if rule == "feedback" else Late)(width, rule, 0)

    def forward(self, x):
        h = x[..., -1:]
        obs = x[..., :1] * self.score(x[..., 4:6])
        d = math.sqrt(H0) * (h / H0) ** self.score.power()
        return self.base(torch.cat((x[..., :4], obs, d * obs, h), -1))


def model(task, width, *, rule="scalar", strength=1, fixed=False):
    if (
        not isinstance(task, feature.Pair)
        or task.name not in SYSTEMS
        or type(fixed) is not bool
        or type(strength) is bool
        or strength not in (0, 0.5, 1, 2, "learn")
        or rule not in ("scalar", "feedback", "linear", "disk", "gru", "liquid")
        or (rule != "scalar" and strength != 1)
    ):
        raise ValueError("Expected a signed task and a supported rule and strength")
    return Signed(width, rule, strength, fixed)
