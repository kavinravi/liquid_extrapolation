"""Causal sequence predictors and small calibrated rigid-body controls."""

import math

import torch
from torch import nn

from extension.flow import STEP, PathModel
from turns.models import Axis

from . import PERIOD, AttitudeTask


class Sequence(nn.Module):
    def __init__(self, task, width, kind):
        super().__init__()
        if not isinstance(task, AttitudeTask):
            raise ValueError(task)
        if kind == "standalone":
            size = round(2.5 * width)
            self.net = nn.GRU(7, size, batch_first=True)
            self.head = nn.Linear(size, 1)
        else:
            axis = kind.startswith("axis")
            self.net = PathModel("token_" + ("spiral" if axis else kind), width, features=7)
            if axis:
                self.net.cell = Axis(width, kind)

    def path(self, x):
        features = torch.cat((x[..., :3], x[..., 3:6] / 4, x[..., 7:] * (STEP / (16 * PERIOD))), -1)
        if isinstance(self.net, nn.GRU):
            return self.head(self.net(features)[0])
        return self.net(features)

    def forward(self, x):
        return self.path(x) * x[..., 6:7]


def rotate(h, r):
    angle = torch.linalg.vector_norm(r, dim=-1, keepdim=True)
    cross = torch.linalg.cross(r, h)
    a = torch.sinc(angle / math.pi)
    b = 0.5 * torch.sinc(angle / math.tau).square()
    return h + a * cross + b * torch.linalg.cross(r, cross)


KINDS = ("blind", "rigid", "rate", "phase", "both", "fixed", "learned", "linear")


class Motion(nn.Module):
    def __init__(self, task, width, kind):
        super().__init__()
        if not isinstance(task, AttitudeTask) or kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.scale = 2.0 if kind == "blind" else 0.03
        self.calibration = nn.Linear(3, 3)
        nn.init.zeros_(self.calibration.weight)
        nn.init.zeros_(self.calibration.bias)
        self.extra = nn.ParameterDict()
        if kind in ("rate", "both"):
            self.extra["decay"] = nn.Parameter(torch.tensor([0.01, 0.0]))
        if kind in ("phase", "both"):
            self.extra["phase"] = nn.Parameter(torch.zeros(2))
        if kind == "learned":
            self.extra["bracket"] = nn.Parameter(torch.zeros(()))

    def increments(self, x):
        omega = x[..., 3:6]
        g = self.scale * self.calibration(omega)
        if self.kind != "blind":
            g = g + omega
        r = -x[..., 7:] * g
        if self.kind in ("fixed", "learned"):
            # First block has no previous block. All blocks in one record have equal duration.
            c = self.extra["bracket"] if self.kind == "learned" else 1 / 12
            correction = torch.linalg.cross(r[:, 1:], r[:, :-1])
            r = torch.cat((r[:, :1], r[:, 1:] + c * correction), 1)
        return r

    def step(self, h, r):
        if self.kind == "linear":
            return h + torch.linalg.cross(r, h)
        if self.kind in ("phase", "rate", "both"):
            theta = torch.linalg.vector_norm(r, dim=-1, keepdim=True)
            # Zero increments must map h to itself with a finite first derivative.
            n = r / torch.where(theta > 0, theta, 1.0)
            s = (h * n).sum(-1, keepdim=True)
            if "phase" in self.extra:
                a, b = self.extra["phase"]
                r = r * (1 + (a + b * s) * s)
            if "decay" in self.extra:
                d, e = self.extra["decay"]
                h = h + (-theta * (d + e * s).square()).expm1() * (h - s * n)
        return rotate(h, r)

    def path(self, x):
        h = x[:, 0, :3]
        out = []
        for r in self.increments(x).unbind(1):
            h = self.step(h, r)
            out.append(h)
        return torch.stack(out, 1)

    def forward(self, x):
        return self.path(x)[..., :1] * x[..., 6:7]
