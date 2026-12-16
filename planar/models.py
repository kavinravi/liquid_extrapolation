"""A shared physical field, optionally corrected by the same Transformer at each token."""

import math

import torch
from torch import nn

from readouts.models import Sequence

RULES = ("field", "zero", "drift", "euler", "frozen", "refined")
CONTEXTS = ("swiglu", "gru", "liquid", "shear")


class Field(nn.Module):
    def __init__(self, task, width, kind):
        super().__init__()
        if kind not in RULES + CONTEXTS:
            raise ValueError(kind)
        self.kind = kind
        self.register_buffer("base", torch.zeros(2, 2) if kind == "zero" else torch.eye(2))
        self.offset = nn.Parameter(torch.zeros(2, 2))
        self.sensor = nn.Parameter(torch.zeros(3, 2))
        if kind != "drift":
            p = torch.arange(-2, 3, dtype=torch.float32)
            self.register_buffer("k", torch.cartesian_prod(p, p)[13:])
            self.register_buffer("scale", torch.linalg.vector_norm(self.k, dim=1).repeat(2))
            self.coef = nn.Parameter(torch.zeros(2, 24, 2))
        if kind in CONTEXTS:
            self.controller = Sequence(task, width, kind)
            head = nn.Linear(width, 2, bias=False)
            nn.init.zeros_(head.weight)
            self.controller.net.head[-1] = head

    def states(self, x, *, correction=True):
        t = x[..., 4:]
        cmd = x[..., 2].long()
        z = x[:, 0, :2]
        drift = (self.base + self.offset)[cmd]
        if self.kind == "drift":
            return z[:, None] + (t * drift).cumsum(1)
        if self.kind in CONTEXTS and correction:
            drift = drift + 0.1 * self.controller.path(x).tanh()
        steps = 2 if self.kind == "refined" else 1
        weights = (self.coef / self.scale[:, None])[cmd]
        initial = z
        path = []
        for dt, d, w in zip((t / steps).unbind(1), drift.unbind(1), weights.unbind(1), strict=True):

            def rate(p):
                phase = math.tau * (p @ self.k.T)
                basis = torch.cat((phase.cos(), phase.sin()), -1)
                return d + torch.bmm(basis.unsqueeze(1), w).squeeze(1)

            for _ in range(steps):
                a = rate(initial if self.kind == "frozen" else z)
                if self.kind in ("euler", "frozen"):
                    z = z + dt * a
                else:
                    b = rate(z + dt * a / 2)
                    c = rate(z + dt * b / 2)
                    e = rate(z + dt * c)
                    z = z + (dt / 6) * (a + 2 * b + 2 * c + e)
            path.append(z)
        return torch.stack(path, 1)

    def path(self, x, *, correction=True):
        z = self.states(x, correction=correction)
        phi = math.tau * torch.cat((z, z.sum(-1, keepdim=True)), -1)
        c, s = (2 * self.sensor).unbind(-1)
        return (c * phi.cos() + s * phi.sin()).sum(-1, keepdim=True)

    def forward(self, x):
        return self.path(x) * x[..., 3:4]
