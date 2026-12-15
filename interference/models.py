"""Mixed feedback, a power scan and one-step memory in a common rotation model."""

from math import pi
import torch
from torch import nn

from exchange.models import rotation
from extension.flow import PathModel, STEP
from interference import Interference

HALF = pi / 2
COLUMNS = {"shared": (0, 1, 2), "memory": (1, 2), "state": (0,), "power": (1,), "local": (2,)}


def first_switch(x, beta):
    """Fast exact expression when a run with spectator i ends with its first switch."""
    k = x.shape[1] - 1
    pos = torch.arange(k, device=x.device)
    sign = 1 - 2 * (pos % 2)
    theta = torch.where(x[:, 0, 3].bool(), x[:, 0, 1], x[:, 0, 0])
    h = x[:, :k, 5]
    delta = 1 - h
    # Matmul avoids the nondeterministic floating cumsum on some CUDA builds.
    prefix = (delta * sign) @ (pos[:, None] < pos[None, :]).to(delta.dtype)
    measured = prefix + (1 - h * x[:, :k, 4]) * sign
    path = ((theta[:, None] + pos + 2) * HALF).cos() * (measured * HALF).cos()
    area = (delta * sign).sum(1) * HALF
    r, w = area.cos(), area.sin()
    s = (delta * HALF).sin().square()
    terms = torch.stack((-w.square(), ((1 - 2 * s).prod(1) - 1) * 0.5, -s[:, -1]), 1)
    g = 1 + (terms * beta[:, -1]).sum(-1)
    a = HALF * x[:, -1, 4] * x[:, -1, 5] * r * g
    terminal = -(theta * pi).sin() * r * ((-1) ** k * a.sin() - w * a.cos())
    return torch.cat((path, terminal[:, None]), 1)


def rollout(x, beta):
    """General sequential rollout, including earlier switches and arbitrary initial angles."""
    angles = HALF * x[:, 0, :2]
    z, v = torch.complex(angles.cos(), angles.sin()).unbind(-1)
    w = torch.zeros_like(z)
    pz = pv = torch.ones_like(x[:, 0, 0])
    pw = last = area = torch.zeros_like(pz)
    first = prior = x[:, 0, 3].bool()
    aligned = torch.where(first, x[:, 0, 0], x[:, 0, 1]) == 1
    fresh = torch.ones_like(first)
    out = []
    for j, (bit, read, h) in enumerate(x[..., 3:].permute(1, 2, 0)):
        b = bit.bool()
        a, y = torch.where(b, v, z), torch.where(b, z, v)
        px, py = torch.where(b, pv, pz), torch.where(b, pz, pv)
        p = torch.where(
            fresh & aligned, (HALF * area).cos().square(), y.real.square() + y.imag.square()
        )
        p = torch.where(fresh & (b == first), 1.0, p)
        terms = torch.stack((p - 1, py - 1, -last * (b != prior)), 1)
        t = HALF * h * (1 + (terms * beta[:, j]).sum(-1))
        c, s = rotation(p, t)
        cm, sm = rotation(p, t * read)
        out.append(((-cm * w + sm * y * a) * y).real)
        u, w = -c * w + s * y * a, c * a + s * y.conj() * w
        z, v = torch.where(b, z, u), torch.where(b, u, v)
        last, prior = ((1 - h) * HALF).sin().square(), b
        area = area + (-1) ** j * (1 - h)
        fresh = fresh & (b == first)
        px, pw = (1 - last) * px + last * pw, last * px + (1 - last) * pw
        pz, pv = torch.where(b, pz, px), torch.where(b, px, pv)
    return torch.stack(out, 1)


def motion(x, beta):
    bit = x[..., 3].bool()
    eligible = (torch.where(bit[:, 0], x[:, 0, 0], x[:, 0, 1]) == 1) & (bit[:, 0] != bit[:, -1])
    eligible = eligible & (bit[:, :-1] == bit[:, :1]).all(1)
    simulate = first_switch if eligible.all() else rollout
    return simulate(x.double(), beta.double()).to(x.dtype).unsqueeze(-1)


class Model(nn.Module):
    def __init__(self, task, width, *, kind):
        super().__init__()
        if not isinstance(task, Interference):
            raise ValueError("Expected the mixed rotation task")
        self.kind = kind
        if kind in COLUMNS:
            self.weight = nn.Parameter(torch.zeros(len(COLUMNS[kind])))
            self.register_buffer("basis", torch.eye(3)[list(COLUMNS[kind])])
        else:
            layer = kind.removeprefix("plain_").removeprefix("scan_")
            self.net = PathModel("token_" + layer, width, 8, 1 if kind.startswith("plain_") else 3)

    def rates(self, x):
        if self.kind in COLUMNS:
            return (4 * self.weight @ self.basis).expand(*x.shape[:2], 3)
        angles = x[..., :2] * HALF
        direct = self.kind.startswith("plain_")
        read = x[..., 4:5] if direct else torch.ones_like(x[..., 4:5])
        h = torch.cat(
            (angles.sin(), angles.cos() * x[..., 2:3], x[..., 2:4], read, x[..., 5:] * STEP), -1
        )
        output = self.net(h)
        if direct:
            return output
        beta = 1.2 * output.tanh()
        if self.kind.startswith("scan_"):
            return torch.cat((torch.zeros_like(beta[..., :1]), beta[..., 1:]), -1)
        return beta

    def forward(self, x):
        beta = self.rates(x)
        return beta if self.kind.startswith("plain_") else motion(x, beta)
