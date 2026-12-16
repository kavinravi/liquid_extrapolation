"""Continuous command history with linear dependence on the observed voltage changes."""

import torch

from basisfit import Basis, combine
from contexts import COUNT, META


class Trace(Basis):
    def __init__(self, task, width, *, spec, rule):
        if rule not in ("project", "ridge"):
            raise ValueError(rule)
        super().__init__(task, width, spec=spec, rule=rule)

    def forward(self, x):
        past = x[:, 0, :META].reshape(len(x), COUNT, 4)
        commands = torch.cat((past[..., [0, 1, 3]], x[..., META:]), 1)
        f = self.features(commands)
        a = f[:, :COUNT]
        b = f[:, COUNT:] - a[:, -1:]
        # Fit a free voltage offset on the observed path, but forecast changes from its end.
        a = a - a.mean(1, keepdim=True)
        r = past[..., 2:3]
        r = r - r.mean(1, keepdim=True)
        if self.rule == "project":
            return b @ (a.transpose(1, 2) @ r) / a.shape[-1]
        return combine(a, b, r, self.rule)
