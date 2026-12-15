"""Observation networks that separate nonlinearity from an intercept under pure noise."""

import math

import torch
from torch import nn

from feature import Learned, Pair, Score
from innovation import Late
from sensor import Table


class Cosine(nn.Module):
    def __init__(self, width, square, fixed):
        super().__init__()
        self.square = square
        self.features = nn.Linear(2, width)
        self.out = nn.Linear(width, 1, bias=False)
        with torch.no_grad():
            scale = torch.tensor([0.25, 1.0, 2.0, 4.0])[torch.arange(width) % 4]
            self.features.weight.normal_().mul_(scale[:, None])
            self.features.bias.uniform_(-math.pi, math.pi)
        if fixed:
            self.features.requires_grad_(False)

    def forward(self, x):
        w = self.features.weight
        if self.square:
            expectation = torch.sinc(w / math.pi).prod(-1)
        else:
            expectation = (-0.5 * w.square().sum(-1)).exp()
        return self.out(self.features(x).cos() - self.features.bias.cos() * expectation)


class Observation(nn.Module):
    def __init__(self, width, kind, square, large, free, fixed):
        super().__init__()
        self.kind = "raw" if kind == "raw" or free else kind
        if kind == "cosine":
            self.net = Cosine(width, square, fixed)
        else:
            self.net = Score(width, kind, square)
        if large:
            with torch.no_grad():
                self.net.hidden.weight.mul_(6)
                self.net.hidden.bias.mul_(6)
                self.net.out.weight.div_(6)
                self.net.out.bias.div_(6)
        if free:
            self.intercept = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        v = self.net(x)
        return v + self.intercept if hasattr(self, "intercept") else v


class Sensor(Learned):
    def __init__(self, width, kind, square, rule, table, large, free, fixed):
        nn.Module.__init__(self)
        self.base = Table(width, "table", rule) if table else Late(width, rule, 0)
        self.score = Observation(width, kind, square, large, free, fixed)


def model(task, width, *, kind, rule="feedback", table=True, large=False, free=False, fixed=False):
    if (
        not isinstance(task, Pair)
        or kind not in ("raw", "stein", "cosine")
        or rule not in ("feedback", "linear")
        or not all(type(v) is bool for v in (table, large, free, fixed))
        or (fixed and kind != "cosine")
        or (large and kind == "cosine")
        or (free and kind == "raw")
    ):
        raise ValueError("Expected a supported observation, rule and intervention")
    return Sensor(
        width, kind, task.name in ("feature_wave", "feature_poly"), rule, table, large, free, fixed
    )
