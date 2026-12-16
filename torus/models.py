"""Predict the line used to average a Fourier velocity, or learn the coordinates."""

import math

import torch
from torch import nn

from charted import OrbitModel
from orbits import SCALE
from orbits.models import Chart


class Line(OrbitModel):
    def __init__(self, task, width, *, rule, steps, band=4):
        super().__init__(task, width, frame="fourier", steps=steps, band=band)
        if rule not in ("mean", "tangent", "iterate", "rk4"):
            raise ValueError(rule)
        self.rule = rule

    def mean(self, z, line):
        p = math.tau * ((z + 0.5 * line) @ self.k.T)
        window = torch.sinc(line @ self.k.T)
        w = self.raw / self.scale[:, None, None]
        return (p.cos() * window) @ w[:, 0] + (p.sin() * window) @ w[:, 1]

    def update(self, z, h):
        if self.rule == "mean":
            line = h * (self.unit + self.offset)
            mid = z + 0.5 * h * self.mean(z, 0.5 * line)
            return self.offset + self.mean(mid, line)
        a = self.perturbation(z)
        if self.rule == "rk4":
            b = self.perturbation(z + 0.5 * h * (self.unit + a))
            c = self.perturbation(z + 0.5 * h * (self.unit + b))
            d = self.perturbation(z + h * (self.unit + c))
            return (a + 2 * b + 2 * c + d) / 6
        for _ in range(1 if self.rule == "tangent" else 3):
            a = self.offset + self.mean(z, h * (self.unit + a))
        return a

    def main(self, x, t):
        z = x
        delta = torch.zeros_like(x)
        h = t / self.steps
        for _ in range(self.steps):
            step = h * self.update(z, h)
            z = z + h * self.unit + step
            delta = delta + step
        return SCALE * delta


class Flexible(nn.Module):
    """The same physical or transformed solver with a full bivariate latent field."""

    coords = OrbitModel.coords
    undo = OrbitModel.undo
    main = OrbitModel.main
    forward = OrbitModel.forward

    def __init__(self, task, width, *, frame, steps, band=2):
        super().__init__()
        if frame not in ("learned", "physical"):
            raise ValueError(frame)
        self.frame, self.steps = frame, steps
        self.chart = Chart("periodic")
        self.field = OrbitModel(task, width, frame="fourier", steps=steps, band=band)

    @property
    def unit(self):
        return self.field.unit

    def perturbation(self, z):
        if self.frame == "learned":
            return self.field.perturbation(z)
        y1, u, v = self.coords(z)

        def derivative(w, t):
            p = math.tau * t * self.chart.j
            return math.tau * (p.cos() * w[:, 1] - p.sin() * w[:, 0]).sum(-1, keepdim=True)

        a, b, c = self.chart.raw
        dx, dy = self.field.perturbation(torch.cat((u, v), -1)).split(1, -1)
        dy = dy - derivative(c, u) * (1 + dx)
        dx = dx - derivative(b, y1) * dy
        return torch.cat((dx, dy - derivative(a, z[..., :1]) * (1 + dx)), -1)
