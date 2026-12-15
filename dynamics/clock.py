"""Two-dimensional modes and an optional command-dependent change of coordinates."""

import torch
from torch import nn

from extension.flow import STEP
from extension.structured import StateReadout


def coefficients(d1, d2, a, b, dt):
    """Return exp(dt * [[-d1,a],[-b,-d2]]) - I, continuous at a repeated root."""
    mean = (d1 + d2) * 0.5
    half = (d2 - d1) * 0.5
    z = (half.square() - a * b) * dt.square()
    # Both torch.where branches are evaluated. Avoid differentiating sqrt at zero.
    small = z.abs() < 1e-3
    angle = torch.where(small, 1.0, z.abs()).sqrt()
    c = 2 * torch.where(z > 0, (angle / 2).sinh().square(), -(angle / 2).sin().square())
    s = torch.where(z > 0, angle.sinh(), angle.sin()) / angle
    c = torch.where(small, z * (0.5 + z * (1 / 24 + z / 720)), c)
    s = torch.where(small, 1 + z * (1 / 6 + z * (1 / 120 + z / 5040)), s)
    decay = -dt * mean
    diagonal = decay.expm1() + decay.exp() * c
    factor = decay.exp() * dt * s
    return diagonal + factor * half, factor * a, -factor * b, diagonal - factor * half


def advance(q, v, cq, cv, m11, m12, m21, m22, s=None, t=None, *, nonlinear=True):
    """Operate on displacements so zero time preserves the state bit-for-bit."""
    u, w = q - cq, v - cv
    if s is not None:
        f = w.tanh() if nonlinear else w
        u = u + s * f
        g = u.tanh() if nonlinear else u
        w = w + t * g
    du, dw = m11 * u + m12 * w, m21 * u + m22 * w
    if s is not None:
        dw = dw - t * ((u + du).tanh() - g if nonlinear else du)
        du = du - s * ((v - cv + dw).tanh() - f if nonlinear else dw)
    return q + du, v + dw


class Paired(nn.Module):
    """A stable generator for each pair under a held context. No claim across switches."""

    def __init__(self, width, *, shear="none", clock=STEP):
        super().__init__()
        if shear not in ("none", "linear", "tanh") or width % 2 or clock <= 0:
            raise ValueError("Expected an even state size, a positive clock and a known transform")
        self.shear, self.clock = shear, clock
        self.outputs = 6 if shear == "none" else 8
        middle = round(6 * width / (1 + self.outputs / 2))
        self.map = nn.Sequential(
            nn.Linear(width, middle), nn.SiLU(), nn.Linear(middle, self.outputs * width // 2)
        )

    def forward(self, x, dt):
        cq, cv, r, p, a, b, *transform = self.map(x).chunk(self.outputs, -1)
        m = coefficients(
            2 * (r - 2).sigmoid(),
            2 * (p - 2).sigmoid(),
            2 * (a - 1).sigmoid(),
            2 * (b - 1).sigmoid(),
            dt / self.clock,
        )
        params = (cq.tanh(), cv.tanh(), *m, *(0.75 * v.tanh() for v in transform))
        q = v = torch.zeros_like(cq[:, 0])
        states = []
        for args in zip(*(z.unbind(1) for z in params), strict=True):
            q, v = advance(q, v, *args, nonlinear=self.shear == "tanh")
            states.append(torch.cat((q, v), -1))
        return torch.stack(states, 1)


def paired(task, width, *, shear="none", local=False):
    if task.family not in ("structured", "paths"):
        raise ValueError("Expected a control-only task")
    net = StateReadout(("local" if local else "linear") + "_spiral", width)
    # The state-only trunk has already divided physical time by STEP.
    net.cell = Paired(width, shear=shear, clock=1.0)
    return net
