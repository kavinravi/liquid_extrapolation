"""Change only the normalization in the memory read, or the basis of the angular velocity."""

import torch
from torch import nn

from keyed import SIZE
from keyed.models import Retrieve, model as base


def sparsemax(logits):
    """Simplex projection, Martins & Astudillo (2016), with scores centered for stability."""
    z = logits - logits.amax(-1, keepdim=True)
    sorted_z = z.sort(-1, descending=True).values
    ranks = torch.arange(1, z.size(-1) + 1, device=z.device)
    thresholds = (sorted_z.cumsum(-1) - 1) / ranks
    count = (sorted_z > thresholds).sum(-1, keepdim=True)
    return (z - thresholds.gather(-1, count - 1)).relu()


class Projected(Retrieve):
    def read(self, x):
        if x.size(1) <= SIZE:
            return torch.zeros_like(x[..., :1])
        keys = x[:, :SIZE, :SIZE]
        values = x[:, :SIZE, SIZE : SIZE + 1]
        memory = keys.transpose(1, 2) @ values
        command = x[:, SIZE:, :SIZE] @ (sparsemax(8 * self.score) @ memory)
        return torch.cat((torch.zeros_like(x[:, :SIZE, :1]), command * x[:, SIZE:, -2:-1]), 1)


class Basis(nn.Module):
    """Linear combination of overlapping Gaussians on squared radius."""

    def __init__(self):
        super().__init__()
        self.register_buffer("knots", torch.linspace(-0.2, 3.0, 17))
        self.weight = nn.Parameter(torch.zeros(17))

    def forward(self, p):
        return 2 * (self.weight * torch.exp(-((p - self.knots) / 0.27).square())).sum(
            -1, keepdim=True
        )


def model(task, width, *, kind, projected=True):
    rule = "energy" if kind in ("single", "rational") else None
    net = base(task, width, kind="flex" if kind == "basis" else kind, rule=rule)
    if kind == "basis":
        net.net.extra = Basis()
    return Projected(net.net) if projected else net
