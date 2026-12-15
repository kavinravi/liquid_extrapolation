"""A triangular continuous-time system that can be evaluated with two affine scans."""

import torch
from torch import nn
from torch.nn import functional as F

from extension.structured import StateReadout
from harness import build_model


def mean_decay(x):
    """Integral of exp(-u*x) from u=0 to u=1, including the removable zero."""
    small = x < 1e-3
    ratio = -torch.expm1(-x) / torch.where(small, 1.0, x)
    return torch.where(small, 1 + x * (-0.5 + x * (1 / 6 - x / 24)), ratio)


def affine(gain, drive):
    h = torch.zeros_like(drive[:, 0])
    steps = []
    for w, u in zip(gain.unbind(1), drive.unbind(1), strict=True):
        h = h + w * (u - h)
        steps.append(h)
    return torch.stack(steps, 1)


def transitions(a, u, b, v, g, dt, *, route="rate", rule="integral"):
    """Coefficients of h conditioned on the independent s trajectory. All states start at zero."""
    x, y = a * dt, b * dt
    w = -torch.expm1(-x)
    s = affine(w, u)
    before = torch.cat((torch.zeros_like(s[:, :1]), s[:, :-1]), dim=1)
    if rule == "end":
        context = s
    elif rule == "reset":
        context = w * u
    elif rule == "local":
        context = -torch.expm1(-a) * u
    elif rule == "integral":
        if route == "target":
            # The forcing integral divided by 1-exp(-y), regular also at equal rates.
            weight = torch.exp(-torch.minimum(x, y)) * mean_decay((x - y).abs()) / mean_decay(y)
        else:
            weight = mean_decay(x)
        context = u + (before - u) * weight
    else:
        raise ValueError(rule)
    if route == "rate":
        # Integrate the rate, not its exponential. The target stays fixed within a command.
        return s, -torch.expm1(-y * (1 + g * context)), v
    if route != "target":
        raise ValueError(route)
    return s, -torch.expm1(-y), 0.5 * (v + g * context)


class Integrated(nn.Module):
    """A learned first state modulates either a second state's inverse time constant or target."""

    def __init__(self, width, *, clock, route="rate", rule="integral"):
        super().__init__()
        if clock <= 0:
            raise ValueError("Expected a positive clock")
        self.net = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 5 * width))
        self.route, self.rule, self.clock = route, rule, clock

    def forward(self, x, dt):
        r, u, p, v, g = self.net(x).chunk(5, -1)
        _, gain, drive = transitions(
            F.softplus(r),
            u.tanh(),
            F.softplus(p),
            v.tanh(),
            g.tanh(),
            dt / self.clock,
            route=self.route,
            rule=self.rule,
        )
        return affine(gain, drive)


def integrated(task, width, *, state_only=False, local=False, **kwargs):
    if state_only:
        if task.family not in ("structured", "paths"):
            raise ValueError("Expected control-only inputs")
        model = StateReadout(("local" if local else "linear") + "_spiral", width)
        model.cell = Integrated(width, clock=1.0, **kwargs)
        return model
    if local:
        raise ValueError("The residual version uses the standard attention trunk")
    return build_model(
        task,
        dict(cell="cascade.integral:Integrated", kwargs=dict(clock=task.dt_scale, **kwargs)),
        width,
    )
