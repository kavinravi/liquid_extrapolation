"""Action-conditioned updates. Factories never access the target transition or color tables."""

import torch
from torch import nn

from extension.flow import PathModel
from supplement.cells import ProjectedLSTM, Update


def point(task, width, *, kind):
    if kind not in ("cfc", "gru", "direct", "lstm", "liquid"):
        raise ValueError(kind)
    native = "cfc" if kind in ("direct", "lstm") else kind
    model = PathModel("point_" + native, width, task.input_dim, task.output_dim)
    if kind in ("direct", "lstm"):
        model.cell = Update(width, kind) if kind == "direct" else ProjectedLSTM(width)
        model.kind = kind
    return model


def sharpen(p, power):
    if power == 1:
        return p
    q = p.pow(power)
    return q / q.sum(-1, keepdim=True)


class Simplex(nn.Module):
    """First symbol sets a basis vector. A learned stochastic map follows for each operation."""

    def __init__(self, task, width, *, power=1, logits=False, scale=6.0):
        super().__init__()
        if not task.classification or task.name == "register":
            raise ValueError("Expected an initial-symbol task")
        if power not in (1, 2, 4) or (logits and power != 1) or not 0 < scale <= 32:
            raise ValueError("Invalid transition parameterization")
        self.n = task.input_dim - 4
        self.power, self.logits, self.scale = power, logits, scale
        self.transitions = nn.Parameter(torch.randn(3, self.n, self.n) * 0.075)
        self.decoder = nn.Parameter(torch.randn(self.n, task.output_dim) * 0.04)

    def coefficients(self):
        w = self.transitions * self.scale
        return w if self.logits else w.softmax(-1)

    def forward(self, x):
        h = x[:, 0, : self.n]
        states = [h]
        symbols = x[:, 1:, self.n : -1]
        matrices = (symbols @ self.coefficients().flatten(1)).unflatten(-1, (self.n, self.n))
        for update in matrices.unbind(1):
            p = torch.bmm(h[:, None, :], update).squeeze(1)
            h = p.softmax(-1) if self.logits else sharpen(p, self.power)
            states.append(h)
        return torch.stack(states, 1) @ (self.decoder * 8)
