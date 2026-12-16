"""Explicit integration of a periodic velocity after resolving a reference drift."""

import math

import torch

from charted import OrbitModel
from orbits import SCALE
from torus.models import Line


def weights(omega):
    """Filon weights at the half and full step for a quadratic amplitude interpolant."""
    s = omega.new_tensor([0.5, 1.0]).view(1, 2, 1)
    x = omega[:, None, :] * s * 0.5
    # Centered moments on [-1,1]. The series preserves derivatives through zero.
    small = x.abs() < 0.5
    y = torch.where(small, torch.ones_like(x), x)
    cos = x.cos()
    sin = x.sin()
    a = sin / y
    b = (a - cos) / y
    c = a - 2 * b / y
    z = torch.where(small, x.square(), 0.0)
    a = torch.where(
        small,
        1 + z * (-1 / 6 + z * (1 / 120 + z * (-1 / 5040 + z * (1 / 362880 - z / 39916800)))),
        a,
    )
    b = torch.where(
        small, x * (1 / 3 + z * (-1 / 30 + z * (1 / 840 + z * (-1 / 45360 + z / 3991680)))), b
    )
    c = torch.where(
        small,
        1 / 3 + z * (-1 / 10 + z * (1 / 168 + z * (-1 / 6480 + z * (1 / 443520 - z / 47174400)))),
        c,
    )
    common = s * torch.complex(cos, sin)
    m0 = common * a
    m1 = (0.5 * s * common) * torch.complex(a, b)
    m2 = (0.25 * s.square() * common) * torch.complex(a + c, 2 * b)
    return m0, 4 * (m1 - m2), 2 * m2 - m1


class Filon(OrbitModel):
    def __init__(self, task, width, *, steps, rounds, drift="mean", band=4):
        super().__init__(task, width, frame="fourier", steps=steps, band=band)
        if drift not in ("zero", "unit", "mean") or rounds not in (2, 3, 4):
            raise ValueError("Invalid reference or iteration count")
        self.drift, self.rounds = drift, rounds

    def main(self, x, t):
        z = x.reshape(-1, 2)
        h = t.reshape(-1, 1) / self.steps
        speed = self.unit + self.offset
        c = {"zero": self.unit * 0, "unit": self.unit, "mean": speed}[self.drift]
        line = h * c
        m0, left, right = weights(math.tau * (line @ self.k.T))
        shift = (h * (speed - c))[:, None, :] * x.new_tensor([0.5, 1.0]).view(1, 2, 1)
        w = self.raw / self.scale[:, None, None]

        def amplitude(state):
            p = math.tau * (state @ self.k.T)
            return torch.complex(p.cos(), p.sin())

        def displacement(u):
            return shift + h[:, None, :] * (u.real @ w[:, 0] + u.imag @ w[:, 1])

        total = torch.zeros_like(z)
        for _ in range(self.steps):
            p = amplitude(z[:, None, :])
            base = m0 * p
            d = displacement(base)
            for _ in range(1, self.rounds):
                residual = amplitude(z[:, None, :] + d) - p
                d = displacement(base + left * residual[:, :1] + right * residual[:, 1:])
            z = z + line + d[:, 1]
            total = total + h * (c - self.unit) + d[:, 1]
        return SCALE * total.reshape(x.shape)


class Residual(Line):
    """Classical RK4 applied to the residual after an exact integration along the drift."""

    def __init__(self, task, width, *, steps, band=4):
        super().__init__(task, width, steps=steps, rule="rk4", band=band)

    def update(self, z, h):
        line = h * (self.unit + self.offset)
        mid = z + 0.5 * line
        end = z + line
        q = 0.5 * h * self.mean(z, 0.5 * line)
        v = self.mean(z, line)
        p = self.perturbation(mid)
        b = self.perturbation(mid + q) - p
        c = self.perturbation(mid + q + 0.5 * h * b) - p
        d = self.perturbation(end + h * (v + c)) - self.perturbation(end)
        return self.offset + v + (2 * b + 2 * c + d) / 6
