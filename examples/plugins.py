"""Minimal external models. Neither factory is registered in the harness."""

import math

import torch
from torch import nn


def recurrent(task, width, *, layers=1):
    class Predictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(task.input_dim, width, layers, batch_first=True)
            self.readout = nn.Linear(width, task.output_dim)

        def forward(self, x):
            y = self.readout(self.rnn(x)[0])
            if task.observed:
                return x[..., : task.observed] + x[..., -1:] * y
            return y

    return Predictor()


class Decay(nn.Module):
    """Example drop-in block. Intervals are the raw last input feature."""

    def __init__(self, width, *, rate=1.0):
        super().__init__()
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("rate must be finite and positive")
        self.value = nn.Linear(width, width)
        self.rate = nn.Parameter(torch.full((width,), float(rate)).log())

    def forward(self, x, dt):
        mix = -torch.expm1(-self.rate.exp() * dt)
        h = torch.zeros_like(x[:, 0])
        states = []
        for v, a in zip(self.value(x).tanh().unbind(1), mix.unbind(1), strict=True):
            h = h + a * (v - h)
            states.append(h)
        return torch.stack(states, 1)
