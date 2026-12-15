"""A single learnable exponent on measurement magnitude in the delayed feedback sublayer."""

import math

import torch
from torch import nn

from evidence import Filtering
from innovation import Late


class Scaling(Late):
    def __init__(self, width, initial, learn):
        super().__init__(width, "feedback", 0)
        self.start = initial
        if learn:
            self.offset = nn.Parameter(torch.zeros(()))

    def power(self):
        if hasattr(self, "offset"):
            return 0.5 + (8 * self.offset + math.atanh(self.start - 0.5)).tanh()
        return self.start

    def forward(self, x):
        dt = x[..., -1:]
        value = 0.25 * x[..., 4:5] * (16 * dt) ** self.power()
        return super().forward(torch.cat((x[..., :5], value, dt), -1))


def model(task, width, *, initial, learn):
    if (
        not isinstance(task, Filtering)
        or type(learn) is not bool
        or type(initial) is not int
        or initial not in (0, 1)
    ):
        raise ValueError("Expected a filter, initial exponent zero or one, and Boolean learn")
    return Scaling(width, initial, learn)
