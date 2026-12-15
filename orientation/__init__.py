"""Intervene only at the output of a retrieved-command Transformer."""

import torch
from torch import nn

from displacements.models import model as base
from keyed import SIZE


class Residual(nn.Module):
    def __init__(self, motion):
        super().__init__()
        self.motion = motion

    def forward(self, x):
        return self.motion(x) + x[..., :1]


def model(task, width, *, kind, policy, rule="energy"):
    if kind not in ("swiglu", "gru", "liquid", "hybrid"):
        raise ValueError("Expected a retrieved-command Transformer")
    net = base(task, width, kind=kind, rule=rule)
    out = net.net.head[-1]
    with torch.no_grad():
        if policy == "zero":
            out.weight.zero_()
            out.bias.zero_()
        elif policy == "flip":
            probe = out.weight.new_zeros((2, SIZE + 1, 2))
            probe[:, -1, 1] = 4 / 3
            probe[0, -1, 0], probe[1, -1, 0] = 0.5, -0.5
            a, b = net.net(probe)[:, -1, 0]
            if a < b:
                out.weight.neg_()
                out.bias.neg_()
        elif policy == "skip":
            net.net = Residual(net.net)
        else:
            raise ValueError(policy)
    return net
