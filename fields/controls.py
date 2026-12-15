"""Learn a shared vector field on the observed and latent coordinates of a control task."""

import torch
from torch import nn


class Controlled(nn.Module):
    """Continuous-time reference with an explicit, low-dimensional state."""

    def __init__(self, task, width, *, basis="joint", solver="rk4", size=2):
        super().__init__()
        if (
            task.classification
            or task.input_dim != task.observed + 3
            or size < max(2, task.output_dim)
        ):
            raise ValueError("Expected two controls, duration and enough state coordinates")
        if solver not in ("euler", "midpoint", "rk4"):
            raise ValueError(solver)
        channels, heads = {"joint": (2, 1), "mode": (1, 2), "bilinear": (0, 4)}[basis]
        self.basis, self.solver, self.size = basis, solver, size
        self.observed, self.outputs, self.clock = task.observed, task.output_dim, task.dt_scale
        self.net = nn.Sequential(
            nn.Linear(size + channels, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, heads * size),
        )

    def field(self, h, u, m):
        if self.basis == "joint":
            return 2 * (self.net(torch.cat((h, u, m), -1)) / 2).tanh()
        x = torch.cat((h, u), -1) if self.basis == "mode" else h
        heads = (2 * (self.net(x) / 2).tanh()).split(self.size, -1)
        if self.basis == "mode":
            return heads[0] + m * heads[1]
        return heads[0] + u * heads[1] + m * (heads[2] + u * heads[3])

    def step(self, h, u, m, t):
        k1 = self.field(h, u, m)
        if self.solver == "euler":
            return h + t * k1
        k2 = self.field(h + t * k1 / 2, u, m)
        if self.solver == "midpoint":
            return h + t * k2
        k3 = self.field(h + t * k2 / 2, u, m)
        k4 = self.field(h + t * k3, u, m)
        return h + t * (k1 + 2 * (k2 + k3) + k4) / 6

    def forward(self, x):
        h = x.new_zeros(len(x), self.size)
        result = []
        for event in x.unbind(1):
            if self.observed:
                h = torch.cat((event[:, : self.observed], h[:, self.observed :]), -1)
            u, m, t = event[:, -3:].split(1, -1)
            h = self.step(h, u, m, t / self.clock)
            result.append(h[:, : self.outputs])
        return torch.stack(result, 1)
