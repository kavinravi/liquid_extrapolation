"""A state-only hybrid with nonlinear radial damping and a shared Euclidean norm."""

import torch
from torch import nn

from extension.structured import StateReadout


def reflect(z, v):
    return z if v is None else z - 2 * v * (v * z).sum(-1, keepdim=True)


def exact(x, y, a, w, t, b=None, r=None):
    """Exact displacement. The extra damping vanishes once the radius reaches r."""
    if b is None:
        scale = (-a * t).exp()
    else:
        radius = (x.square() + y.square()).clamp_min(1e-24).sqrt()
        rate = a + b
        outside = (radius - r).clamp_min(0)
        crossing = torch.log1p(rate * outside / (a * r)) / rate
        spent = torch.minimum(t, crossing)
        change = (outside + a * r / rate) * torch.expm1(-rate * spent)
        scale = (1 + change / radius) * (-a * (t - spent)).exp()
    co, si = scale * (w * t).cos() - 1, scale * (w * t).sin()
    return co * x - si * y, si * x + co * y


def midpoint(x, y, a, w, t, b=None, r=None):
    """Implicit midpoint displacement from the nonlinear resolvent in closed form."""
    k = 1 + 0.5 * t * a
    j = 0.5 * t * w
    if b is not None:
        norm2 = x.square() + y.square()
        m = 0.5 * t * b
        outer = k + m
        denom = outer.square() + j.square()
        root = (denom * norm2 - (m * r * j).square()).clamp_min(1e-24).sqrt()
        p = (outer * m * r + root) / denom
        active = norm2 > r.square() * (k.square() + j.square())
        k = k + torch.where(active, m * (1 - r / p.clamp_min(1e-12)), 0.0)
    denom = k.square() + j.square()
    co, si = 2 * (k / denom - 1), 2 * j / denom
    return co * x - si * y, si * x + co * y


class Radial(nn.Module):
    def __init__(self, width, *, nonlinear=True, mixed=True, solver="exact"):
        super().__init__()
        if width % 2 or width < 2 or solver not in ("midpoint", "exact"):
            raise ValueError("Expected an even state size and a supported solver")
        self.nonlinear, self.mixed, self.solver = nonlinear, mixed, solver
        self.sizes = [width, width // 2, width // 2]
        if nonlinear:
            self.sizes.extend((width // 2, width // 2))
        if mixed:
            self.sizes.append(width - 1)
        size = sum(self.sizes)
        hidden = round(6 * width * width / (width + size))
        self.net = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, size))

    def coefficients(self, x):
        c, a, w, *other = self.net(x).split(self.sizes, -1)
        v = None
        if self.mixed:
            raw = other.pop()
            direction = torch.cat((torch.ones_like(raw[..., :1]), raw), -1)
            v = direction * torch.rsqrt(direction.square().sum(-1, keepdim=True))
        args = (0.01 + 2 * (a - 2).sigmoid(), 2 * (w - 1).sigmoid())
        if self.nonlinear:
            b, r = other
            args += (2 * (b - 1).sigmoid(), 0.05 + 0.9 * r.sigmoid())
        return c.tanh(), v, args

    def forward(self, x, dt):
        if not (torch.isfinite(dt) & (dt >= 0)).all():
            raise ValueError("Expected finite nonnegative durations")
        center, basis, params = self.coefficients(x)
        step = exact if self.solver == "exact" else midpoint
        h = torch.zeros_like(x[:, 0])
        out = []
        for i in range(x.shape[1]):
            v = basis[:, i] if self.mixed else None
            u, w = reflect(h - center[:, i], v).chunk(2, -1)
            a, s, *law = (p[:, i] for p in params)
            delta = torch.cat(step(u, w, a, s, dt[:, i], *law), -1)
            h = h + reflect(delta, v)
            out.append(h)
        return torch.stack(out, 1)


def hybrid(task, width, *, local=False, **kwargs):
    if task.family not in ("paths", "structured"):
        raise ValueError("Expected command-only time series")
    net = StateReadout(("local" if local else "linear") + "_spiral", width)
    net.cell = Radial(width, **kwargs)
    return net
