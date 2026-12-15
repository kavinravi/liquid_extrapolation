"""Reparameterize damping with the same initial values as the pilot."""

import math

import torch

from resonance import Oscillator, Switched


class Turn(Oscillator):
    def __init__(self, task, width, *, rate, square=True):
        super().__init__(task, width)
        self.rate = rate
        self.square = square

    def values(self):
        d, g, _ = super().values()
        t = self.rate * self.eta
        eta = (math.sqrt(2 / (1 + math.e)) + t).square() if self.square else 2 * (t - 1).sigmoid()
        return d, g, eta


class Free(Switched):
    def __init__(self, task, width, *, rate):
        super().__init__(task, width, nonlinear=True)
        self.rate = rate

    def forward(self, x):
        pulse = torch.stack((x[..., 0], torch.zeros_like(x[..., 0])), -1)
        mode = x[..., 1].long()
        matrices = (4 * self.a)[mode]
        weights = (math.exp(-0.5) + self.rate * self.scale).square()[mode]
        z = x.new_zeros(len(x), 2)
        q = []
        for j in range(x.shape[1]):
            decay = torch.rsqrt(1 + (z.square() * weights[:, j]).sum(-1, keepdim=True))
            z = (matrices[:, j] * z[:, None, :]).sum(-1) * decay + pulse[:, j]
            q.append(z[:, :1])
        return torch.stack(q, 1)
