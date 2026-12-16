"""Integrate identical generators in learned or physical coordinates."""

import math

import torch
from torch import nn

from orbits import OrbitTask, SCALE
from orbits.models import Chart


class OrbitModel(nn.Module):
    def __init__(self, task, width, *, frame, steps, band=4):
        super().__init__()
        if not isinstance(task, OrbitTask) or steps < 1:
            raise ValueError("Expected an orbit task and positive step count")
        self.frame = frame
        self.steps = steps
        self.offset = nn.Parameter(torch.zeros(2))
        self.register_buffer("unit", torch.tensor([1.0, 0.0]))
        if frame in ("learned", "physical") and band == 4:
            self.chart = Chart("periodic")
            self.raw = nn.Parameter(torch.zeros(4, 2, 2))
        elif frame in ("fourier", "average") and band in (2, 4):
            frequencies = [
                (i, j) for i in range(band + 1) for j in range(-band, band + 1) if i > 0 or j > 0
            ]
            k = torch.tensor(frequencies, dtype=torch.float32)
            self.register_buffer("k", k)
            self.register_buffer("scale", k.abs().amax(1))
            self.raw = nn.Parameter(torch.zeros(len(k), 2, 2))
        else:
            raise ValueError("Unknown integration rule or bandwidth")

    def coords(self, z):
        a, b, c = self.chart.raw / self.chart.j[:, None]
        x, y = z.split(1, -1)
        y1 = y + self.chart.wave(a, x)
        u = x + self.chart.wave(b, y1)
        v = y1 + self.chart.wave(c, u)
        return y1, u, v

    def undo(self, z, y1, u, delta):
        x = z[..., :1]
        a, b, c = self.chart.raw / self.chart.j[:, None]
        du, dv = delta.split(1, -1)
        dy1 = dv + self.chart.difference(c, u, du)
        dx = du + self.chart.difference(b, y1, dy1)
        dy = dy1 + self.chart.difference(a, x, dx)
        return torch.cat((dx, dy), -1)

    def perturbation(self, z, h=None):
        if self.frame in ("fourier", "average"):
            p = math.tau * (z @ self.k.T)
            cos, sin = p.cos(), p.sin()
            if h is not None:
                factor = torch.sinc(h * self.k[:, 0])
                cos, sin = cos * factor, sin * factor
            w = self.raw / self.scale[:, None, None]
            return self.offset + cos @ w[:, 0] + sin @ w[:, 1]

        if self.frame == "physical":
            y1, u, v = self.coords(z)
        else:
            v = z[..., 1:]
        p = math.tau * v * self.chart.j
        w = self.raw / self.chart.j[:, None, None]
        drift = self.offset + p.cos() @ w[:, 0] + p.sin() @ w[:, 1]
        if self.frame == "learned":
            return drift

        def derivative(coef, x):
            a = math.tau * x * self.chart.j
            return math.tau * (a.cos() * coef[:, 1] - a.sin() * coef[:, 0]).sum(-1, keepdim=True)

        a, b, c = self.chart.raw
        dx, dy = drift.split(1, -1)
        dy = dy - derivative(c, u) * (1 + dx)
        dx = dx - derivative(b, y1) * dy
        dy = dy - derivative(a, z[..., :1]) * (1 + dx)
        return torch.cat((dx, dy), -1)

    def main(self, x, t):
        if self.frame == "learned":
            y1, u, v = self.coords(x)
            z = torch.cat((u, v), -1)
        else:
            z = x
        h = t / self.steps
        base = h * self.unit
        delta = torch.zeros_like(x)
        for _ in range(self.steps):
            if self.frame == "average":
                first = 0.5 * h * self.perturbation(z + 0.25 * base, 0.5 * h)
                second = self.perturbation(z + 0.5 * base + first, h)
            else:
                first = 0.5 * h * self.perturbation(z)
                second = self.perturbation(z + 0.5 * base + first)
            change = h * second
            z = z + base + change
            delta = delta + change
        if self.frame == "learned":
            ref = t * self.unit
            delta = self.undo(x, y1, u, delta + ref) - ref
        return SCALE * delta

    def forward(self, x):
        out = self.main(x[..., :2], x[..., -1:])
        return torch.cat((out, torch.zeros_like(out)), -1)
