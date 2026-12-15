"""Scale only the embedding feature. Keep physical time in the gates and the readout."""

import torch
from torch import nn

from aliasing import JITTER
from harness import build_model


class Embedding(nn.Module):
    def __init__(self, original, clock):
        super().__init__()
        self.original, self.clock = original, clock

    def forward(self, x):
        duration = (x[..., -1:] / self.clock - 1) / JITTER
        return self.original(torch.cat((x[..., :-1], duration), -1))


def standardize(task, width, *, model):
    net = build_model(task, model, width)
    net.embed = Embedding(net.embed, task.dt_scale)
    return net
