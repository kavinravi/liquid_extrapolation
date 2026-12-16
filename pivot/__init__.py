"""Reparameterize the same measurement at a different reference duration."""

import math

import torch
from torch import nn

import feature
from signed import SYSTEMS, Odd, Scalar, Signed


class Anchored(Odd):
    def __init__(self, fixed, beta, scale):
        super().__init__(fixed)
        self.beta, self.multiplier = beta, scale
        with torch.no_grad():
            self.weight.div_(scale)

    def forward(self, x):
        f = super().forward(x) * self.multiplier
        return f * ((0.5 - self.power()) * (math.log(2) * self.beta)).exp() if self.beta else f


class Pivot(Signed):
    def __init__(self, strength, fixed, beta, scale):
        nn.Module.__init__(self)
        self.score = Anchored(fixed, beta, scale)
        self.base = Scalar(strength)


def model(task, width, *, strength=1, fixed=False, beta=0.5, scale=1):
    if (
        not isinstance(task, feature.Pair)
        or task.name not in SYSTEMS
        or type(strength) is bool
        or strength not in (0, 0.5, 1, 2, "learn")
        or type(beta) is bool
        or beta not in (0, 0.5, 1)
        or type(scale) is not int
        or scale not in (1, 4)
        or type(fixed) is not bool
        or (fixed and beta)
    ):
        raise ValueError("Expected a signed task and a supported measurement parameterization")
    return Pivot(strength, fixed, beta, scale)
