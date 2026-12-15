"""Two-coordinate linear modes whose speed depends on another evolving state."""

import torch
from torch import nn
from torch.nn import functional as F

from cascade.integral import affine, mean_decay
from dynamics.clock import advance, coefficients
from extension.structured import StateReadout


def duration(rate, target, coupling, dt, *, square, rule):
    x = rate * dt
    if rule == "local":
        context = -torch.expm1(-rate) * target
    else:
        end = affine(-torch.expm1(-x), target)
        if rule == "end":
            context = end
        elif rule == "integral":
            start = torch.cat((torch.zeros_like(end[:, :1]), end[:, :-1]), 1)
            delta = start - target
            phi = mean_decay(x)
            context = target + delta * phi
        else:
            raise ValueError(rule)
    if square:
        context = context.square()
        if rule == "integral":
            # Var(exp(-x U)) for uniform U, evaluated without cancellation at small x.
            var = torch.where(
                x < 0.01,
                x.square() * (1 - x + (17 / 30) * x.square()) / 12,
                mean_decay(2 * x) - phi.square(),
            )
            context = context + delta.square() * var
    return dt * (1 + coupling * context)


class Paced(nn.Module):
    def __init__(self, width, *, square=False, rule="integral"):
        super().__init__()
        if width % 2 or rule not in ("integral", "local", "end"):
            raise ValueError("Expected even width and a known time rule")
        self.square, self.rule = square, rule
        inner = round(6 * width / 5.5)
        self.map = nn.Sequential(
            nn.Linear(width, inner), nn.SiLU(), nn.Linear(inner, 9 * width // 2)
        )

    def forward(self, x, dt):
        r, u, g, cq, cv, p, q, a, b = self.map(x).chunk(9, -1)
        t = duration(F.softplus(r), u.tanh(), g.tanh(), dt, square=self.square, rule=self.rule)
        m = coefficients(
            2 * (p - 2).sigmoid(),
            2 * (q - 2).sigmoid(),
            2 * (a - 1).sigmoid(),
            2 * (b - 1).sigmoid(),
            t,
        )
        h = v = torch.zeros_like(cq[:, 0])
        states = []
        for args in zip(*(z.unbind(1) for z in (cq.tanh(), cv.tanh(), *m)), strict=True):
            h, v = advance(h, v, *args)
            states.append(torch.cat((h, v), -1))
        return torch.stack(states, 1)


def paced(task, width, **kwargs):
    if task.name == "silverbox_dev":
        net = StateReadout("local_spiral", width)
        net.embed = nn.Linear(task.input_dim - 1, width)
    elif task.family in ("paths", "structured"):
        net = StateReadout("linear_spiral", width)
    else:
        raise ValueError("Expected a control-only observation model")
    net.cell = Paced(width, **kwargs)
    return net
