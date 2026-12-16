"""A rotating direction of shear in each hidden pair, plus small physical controls."""

import math

import torch
from torch import nn

from extension.flow import STEP, Flow, PathModel

from . import ReadoutTask

CELLS = ("shear", "translation", "left", "parallel", "tangent")
PHYSICAL = ("uniform", "shear1", "shear2", "negative", "zero", "euler", "held")


class Shear(Flow):
    """The speed along n is constant, while its perpendicular speed responds to n dot h."""

    def __init__(self, d, mode):
        nn.Module.__init__(self)
        if d % 2 or mode not in CELLS:
            raise ValueError((d, mode))
        self.mode = mode
        self.size = 4 if mode == "tangent" else 5
        out = self.size * d // 2
        width = round(6 * d * d / (d + out))
        self.coef = nn.Sequential(nn.Linear(d, width), nn.SiLU(), nn.Linear(width, out))
        if mode == "parallel":
            self.angle = nn.Parameter(torch.zeros(d // 2))

    def step(self, h, p, t):
        u, v, *cs, angle = p.unbind(-1)
        if self.mode == "parallel":
            # Keep a common axis and use the last coefficient as an input phase.
            angle, bias = self.angle, angle
        else:
            bias = 0.0
        co, si = angle.cos(), angle.sin()
        x, y = h.unbind(-1)
        a = co * x + si * y
        if self.mode == "translation":
            a = torch.zeros_like(a)
        shift = u * t
        if self.mode == "tangent":
            extra = cs[0] * math.tau * (a + shift / 2)
        else:
            argument = math.tau * a + bias
            if self.mode != "left":
                argument = argument + math.pi * shift
            extra = cs[0] * argument.cos() + cs[1] * argument.sin()
            if self.mode != "left":
                extra = extra * torch.sinc(shift)
        across = t * (v + extra)
        return h + torch.stack((co * shift - si * across, si * shift + co * across), -1)

    def forward(self, x, dt):
        params = self.coef(x).unflatten(-1, (-1, self.size))
        h = x.new_zeros((len(x), x.shape[-1] // 2, 2))
        states = []
        for p, t in zip(params.unbind(1), dt.unbind(1), strict=True):
            h = self.step(h, p, t)
            states.append(h.flatten(1))
        return torch.stack(states, 1)


class Sequence(nn.Module):
    def __init__(self, task, width, kind):
        super().__init__()
        if not isinstance(task, ReadoutTask):
            raise ValueError(task)
        if kind == "standalone":
            size = round(2.5 * width)
            self.net = nn.GRU(11, size, batch_first=True)
            self.head = nn.Linear(size, 1)
        else:
            self.net = PathModel(
                "token_" + ("spiral" if kind in CELLS else kind), width, features=11
            )
            if kind in CELLS:
                self.net.cell = Shear(width, kind)

    def path(self, x):
        start = x[..., :2]
        cmd, t = x[..., 2:3], x[..., 4:]
        a, b = math.tau * start, math.tau * 4 * t
        first = torch.arange(x.shape[1], device=x.device)[None, :, None] == 0
        features = torch.cat(
            (start, first * a.sin(), first * a.cos(), cmd, 1 - cmd, b.cos(), b.sin(), t * STEP), -1
        )
        if isinstance(self.net, nn.GRU):
            return self.head(self.net(features)[0])
        return self.net(features)

    def forward(self, x):
        return self.path(x) * x[..., 3:4]


class Motion(nn.Module):
    """Two exact triangular flows in the observed coordinates with a common learned reading."""

    def __init__(self, task, width, kind):
        super().__init__()
        if not isinstance(task, ReadoutTask) or kind not in PHYSICAL:
            raise ValueError(kind)
        self.kind = kind
        self.speed = nn.Parameter(torch.zeros(2, 2))
        initial = [[0.43, -1.0 if kind == "negative" else 1.0], [0.87, 0.36]]
        self.register_buffer("base", torch.zeros(2, 2) if kind == "zero" else torch.tensor(initial))
        self.sensor = nn.Parameter(torch.zeros(3, 2))
        if kind != "uniform":
            modes = 1 if kind == "shear1" else 2
            self.coef = nn.Parameter(torch.zeros(2, modes, 2))
            self.register_buffer("k", torch.arange(1, modes + 1))

    def states(self, x):
        z = x[:, 0, :2]
        initial = z
        cmd = x[..., 2].long()
        dt = x[..., 4:]
        delta = (self.base + self.speed)[cmd] * dt
        if self.kind == "uniform":
            return z[:, None] + delta.cumsum(1)
        axis = torch.stack((1 - cmd, cmd), -1).to(x.dtype)
        weights = self.coef[cmd]
        path = []
        for d, a, w, t in zip(*(v.unbind(1) for v in (delta, axis, weights, dt)), strict=True):
            start = initial if self.kind == "held" else z
            mid = (start * a).sum(-1, keepdim=True) * self.k
            if self.kind != "euler":
                shift = (d * a).sum(-1, keepdim=True) * self.k
                mid = mid + shift / 2
            phase = math.tau * mid
            speed = w[..., 0] * phase.cos() + w[..., 1] * phase.sin()
            if self.kind != "euler":
                speed = speed * torch.sinc(shift)
            z = z + d + (1 - a) * t * speed.sum(-1, keepdim=True)
            path.append(z)
        return torch.stack(path, 1)

    def path(self, x):
        z = self.states(x)
        phase = math.tau * torch.cat((z, z.sum(-1, keepdim=True)), -1)
        c, s = (2 * self.sensor).unbind(-1)
        return (c * phase.cos() + s * phase.sin()).sum(-1, keepdim=True)

    def forward(self, x):
        return self.path(x) * x[..., 3:4]
