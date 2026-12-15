"""Fit offsets and the rate law from positions, keeping the read time out of the dynamics."""

from math import pi
import torch
from torch import nn

from exchange import Exchange
from extension.flow import PathModel, STEP


def rotation(power, t):
    arg = power * t.square()
    small = arg < 1e-3
    angle = torch.where(small, 1.0, arg).sqrt()
    c = torch.where(small, 1 + arg * (-0.5 + arg / 24), angle.cos())
    s = torch.where(small, 1 + arg * (-1 / 6 + arg / 120), angle.sin() / angle)
    return c, t * s


def phase(offset, x):
    z, v = x[:, 0, :2].unbind(-1)
    out = []
    for b, r, h in x[..., 3:].permute(1, 2, 0):
        choice = b.bool()
        a = z + v + torch.where(choice, offset[1], offset[0])
        z, v = torch.where(choice, z, a), torch.where(choice, a, v)
        out.append((z + v).cos() * (r * h * (pi / 2)).sin())
    return torch.stack(out, 1).unsqueeze(-1)


def evolve(x, offset, rate, clock):
    if clock not in ("state", "power", "local"):
        raise ValueError(clock)
    angles = x[:, 0, :2]
    z, v = torch.complex(angles.cos(), angles.sin()).unbind(-1)
    w = torch.zeros_like(z)
    pz = pv = torch.ones_like(x[:, 0, 0])
    last = pw = torch.zeros_like(pz)
    prior = nominal = torch.ones_like(pz, dtype=torch.bool)
    out = []
    for j, (bit, r, h) in enumerate(x[..., 3:].permute(1, 2, 0)):
        b = bit.bool()
        a, y = torch.where(b, v, z), torch.where(b, z, v)
        eta = torch.where(b, offset[1], offset[0])
        u = y * torch.complex(eta.cos(), eta.sin())
        px, py = torch.where(b, pv, pz), torch.where(b, pz, pv)
        # Up through letter two all three controls are algebraically identical.
        # Use a shared expression to exclude a training signal from roundoff.
        if j < 2:
            p = control = py
        else:
            p = torch.where(nominal, 1.0, y.real.square() + y.imag.square())
            if clock == "state":
                control = p
            elif clock == "power":
                control = py
            else:
                control = 1 - last * (b != prior)
        g = 1 + rate[:, j] * (control - 1)
        t = h * (pi / 2) * g
        c, s = rotation(p, t)
        cm, sm = rotation(p, t * r)
        measured = -cm * w + sm * u * a
        out.append((measured * y).real)
        nominal = nominal & (h == 1)
        c, s = torch.where(nominal, 0.0, c), torch.where(nominal, 1.0, s)
        a, w = -c * w + s * u * a, c * a + s * u.conj() * w
        z, v = torch.where(b, z, a), torch.where(b, a, v)
        last, prior = ((1 - h) * (pi / 2)).sin().square(), b
        px, pw = (1 - last) * px + last * pw, last * px + (1 - last) * pw
        pz, pv = torch.where(b, pz, px), torch.where(b, px, pv)
    return torch.stack(out, 1).unsqueeze(-1)


class Model(nn.Module):
    def __init__(self, task, width, *, kind, clock="state"):
        super().__init__()
        if not isinstance(task, Exchange):
            raise ValueError("Expected a rotation experiment")
        self.kind = kind
        self.clock = clock
        if not kind.startswith("plain_"):
            self.offset = nn.Parameter(torch.zeros(2))
        if kind == "shared":
            self.slope = nn.Parameter(torch.zeros(()))
        elif kind not in ("phase", "fixed"):
            self.net = PathModel("token_" + kind.removeprefix("plain_"), width, features=8)

    def forward(self, x):
        if self.kind == "phase":
            return phase(self.offset, x)
        if self.kind == "fixed":
            rate = torch.zeros_like(x[..., 0])
        elif self.kind == "shared":
            rate = (2 * self.slope).expand_as(x[..., 0])
        else:
            raw = self.kind.startswith("plain_")
            angles = x[..., :2]
            read = x[..., 4:5] if raw else torch.ones_like(x[..., 4:5])
            features = torch.cat(
                (angles.sin(), angles.cos() * x[..., 2:3], x[..., 2:4], read, STEP * x[..., 5:]), -1
            )
            y = self.net(features)
            if raw:
                return y
            rate = 1.2 * y[..., 0].tanh()
        return evolve(x, self.offset, rate, self.clock)
