"""Let sensor identity and time set the rates before the signed measurement enters."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from evidence import Filtering
from evidence.models import filter_path
from extension.flow import PathModel, STEP
from harness.models import _TimedCell
from src.models import CfC
from study.models import Relaxation

DRIVEN = ("feedback", "linear", "bounded", "disk")
ORDINARY = ("swiglu", "gru", "affine", "liquid", "cfc", "delta")


def multiplier(angle, vertices):
    if vertices == 0:
        return angle.cos(), angle.sin()
    if type(vertices) is not int or vertices < 3:
        raise ValueError("A polygon needs at least three vertices")
    step = math.tau / vertices
    scaled = angle / step
    start = scaled.floor()
    p = scaled - start
    x = step * start
    u = 1 + p * (math.cos(step) - 1)
    v = p * math.sin(step)
    c, s = x.cos(), x.sin()
    return u * c - v * s, v * c + u * s


def rotation(amount, decay, vertices=0):
    """Return the imaginary part of z <- rotation * (1 + a * (z - 1)), z0 = 1."""
    c, s = multiplier(amount, vertices)
    x = torch.ones_like(amount[:, 0])
    y = torch.zeros_like(x)
    history = []
    for a, u, v in zip(decay.unbind(1), c.unbind(1), s.unbind(1), strict=True):
        p = 1 + a * (x - 1)
        q = a * y
        x, y = p * u - q * v, p * v + q * u
        history.append(y)
    return torch.stack(history, 1)


class DirectRotation(nn.Module):
    def __init__(self, mapping):
        super().__init__()
        self.map = mapping

    def forward(self, u, dt):
        rate, value = self.map(u).chunk(2, -1)
        return rotation(value * dt.sqrt(), (-F.softplus(rate) * dt).exp())


class Zero(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


class Late(nn.Module):
    def __init__(self, width, kind, vertices):
        super().__init__()
        self.kind, self.vertices = kind, vertices
        self.trunk = PathModel("token_" + ("affine" if kind in DRIVEN else kind), width, features=5)
        # Expose the residual stream after the last attention using the shared trunk unchanged.
        self.head, self.norm, self.cell = self.trunk.head, self.trunk.norm, self.trunk.cell
        self.trunk.head, self.trunk.norm, self.trunk.cell = nn.Identity(), nn.Identity(), Zero()
        if kind in ORDINARY:
            self.gain = nn.Linear(width, width)
            self.raw = nn.Linear(1, width, bias=False)

    def forward(self, x):
        dt = x[..., -1:]
        z = self.trunk(torch.cat((x[..., :4], dt), -1))
        u = self.norm(z)
        if self.kind in DRIVEN:
            rate, gain = self.cell.map(u).chunk(2, -1)
            amount = gain * x[..., 5:6]
            decay = (-F.softplus(rate) * dt).exp()
            if self.kind == "disk":
                state = rotation(amount, decay, self.vertices)
            else:
                state = filter_path(amount, decay, self.kind)
        else:
            v = u + self.raw(x[..., 4:5]) + self.gain(u) * x[..., 5:6]
            if isinstance(self.cell, Relaxation):
                state = self.cell(v, dt / STEP)
            elif isinstance(self.cell, nn.GRU):
                state = self.cell(v)[0]
            elif isinstance(self.cell, CfC):
                state = self.cell(v, dt)
            else:
                state = self.cell(v)
        return self.head(z + state)


def model(task, width, *, kind, vertices=0):
    if not isinstance(task, Filtering) or kind not in (*DRIVEN, *ORDINARY, "direct_disk"):
        raise ValueError("Expected sign observations and a known sublayer")
    if type(vertices) is not int or vertices and (vertices < 3 or kind != "disk"):
        raise ValueError("Only disk admits a polygon control with three or more vertices")
    if kind == "direct_disk":
        net = PathModel("token_affine", width, features=7)
        net.cell = _TimedCell(DirectRotation(net.cell.map))
        return net
    return Late(width, kind, vertices)
