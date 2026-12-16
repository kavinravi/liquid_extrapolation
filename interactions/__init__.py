"""A learned interaction score, with optional marginal terms and an explicit feedback rule."""

import math
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from scipy.special import sici
from torch import nn
from torch.nn import functional as F

import curved
import feature
from harmonic import Cosine
from harness import TASKS
from innovation import Late
from sensor import Table

LAWS = ("twist", "even", "single", "poly")
TWIST = (0.5 - sici(4 * np.pi)[0] / (8 * np.pi)) ** -0.5


def score(law, u, v):
    if law == "twist":
        return TWIST * np.sin(2 * np.pi * u * v)
    if law == "even":
        return np.sqrt(6) * np.cos(np.pi * u) * v
    if law == "single":
        return np.sqrt(3) * v
    return curved.score(law, u, v)


def generate(law, seed, count, split):
    if law == "poly":
        return curved.generate(law, seed, count, split)
    stream = seed + 200000 * (1 + LAWS.index(law))
    x, sign, z, flips = curved.base_inputs("wave", stream, count, split)
    u, v, toss = 2 * z[0] - 1, z[1], z[2]
    a = (x[..., :4] @ np.array(feature.GAINS)) * np.sqrt(x[..., -1].astype(float))
    p = 0.5 + 0.5 * sign * np.tanh(a * score(law, u, v))
    x[..., 4] = u
    x[..., 5] = np.where(toss < p, v, -v)
    return x, sign, z, flips


def increment(law, u, v, a):
    return a * score(law, u, v)


@contextmanager
def installed():
    tasks = {
        "feature_" + law: feature.Pair("feature_" + law, "paths", 7, 1, "weak", "terminal")
        for law in LAWS
    }
    with (
        feature.installed(),
        patch.dict(TASKS, tasks, clear=True),
        patch.object(feature, "increment", increment),
        patch.object(feature, "generate", generate),
    ):
        yield


class Series(nn.Module):
    def __init__(self, degree, full):
        super().__init__()
        self.degree = degree
        self.weight = nn.Parameter(torch.randn(degree, degree) * (0.25 / degree))
        if full:
            self.univariate = nn.Parameter(torch.zeros(2, degree))
        self.register_buffer(
            "scale",
            torch.arange(3, 2 * degree + 2, 2, dtype=torch.float64).sqrt(),
            persistent=False,
        )

    def forward(self, x):
        polys = [torch.ones_like(x), x]
        for j in range(2, self.degree + 1):
            polys.append(((2 * j - 1) * x * polys[-1] - (j - 1) * polys[-2]) / j)
        basis = torch.stack(polys[1:], dim=-1) * self.scale.to(x)
        y = ((basis[..., 0, :] @ self.weight) * basis[..., 1, :]).sum(-1)
        if hasattr(self, "univariate"):
            y = y + (basis * self.univariate).sum((-2, -1))
        return y.unsqueeze(-1)


def log_feedback(amount, rate, h):
    """Use log switch-to-stay ratios, preserving rare transitions even at saturated posteriors."""
    d = F.softplus(rate) * h
    log_rate = torch.where(rate < -20, rate, F.softplus(rate.clamp_min(-20)).log())
    safe = d.clamp_min(1e-6)
    ratio = torch.where(
        d < 1e-6,
        log_rate + h.log() - math.log(2),
        (-torch.expm1(-safe)).log() - torch.log1p(torch.exp(-safe)),
    )
    state = torch.zeros_like(amount[:, 0])
    history = []
    for u, t in zip(amount.unbind(1), ratio.unbind(1), strict=True):
        state = u + 0.5 * (torch.logaddexp(state, t - state) - torch.logaddexp(-state, t + state))
        history.append(state)
    return torch.stack(history, 1).tanh()


class LogLate(Late):
    def forward(self, x):
        h = x[..., -1:]
        z = self.trunk(torch.cat((x[..., :4], h), -1))
        rate, gain = self.cell.map(self.norm(z)).chunk(2, -1)
        return self.head(z + log_feedback(gain * x[..., 5:6], rate, h))


class Model(feature.Learned):
    def __init__(self, width, degree, full, rule, table):
        nn.Module.__init__(self)
        self.score = Series(degree, full) if degree else Cosine(width, True, False)
        self.score.kind = "series" if degree else "cosine"
        if table:
            self.base = Table(width, "table", rule)
        else:
            self.base = (LogLate if rule == "feedback" else Late)(width, rule, 0)


def model(task, width, *, degree=8, full=False, rule="feedback", table=True):
    if (
        not isinstance(task, feature.Pair)
        or task.name.removeprefix("feature_") not in LAWS
        or type(degree) is not int
        or degree not in (0, 3, 8, 16)
        or type(full) is not bool
        or type(table) is not bool
        or (not degree and full)
        or rule
        not in (("feedback", "linear") if table else ("feedback", "linear", "gru", "liquid"))
    ):
        raise ValueError("Expected square observations and a supported score and rule")
    return Model(width, degree, full, rule, table)
