"""Controls for nonlinearity and access to the current command in a coordinate change."""

import torch
from torch import nn

from transport import Transport


class Control(Transport):
    def __init__(self, task, width, *, kind):
        super().__init__(task, width, nonlinear=True)
        self.kind = kind
        if kind == "linear":
            self.f[1] = nn.Identity()
            self.g[1] = nn.Identity()
        elif kind != "global":
            raise ValueError(kind)

    def coordinates(self, state, command, invert=False):
        if self.kind == "global":
            command = torch.zeros_like(command)
        return super().coordinates(state, command, invert)
