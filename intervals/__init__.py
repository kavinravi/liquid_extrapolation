"""Context and observation controls for the held-command sensor."""

import torch
from torch import nn

from contractive import reflect
from exposure import Direct, Integrator, MeanTask, affine
from extension.flow import Flow, PathModel, STEP
from extension.structured import StateReadout


def rotated(m, rate, raw, dt):
    direction = torch.cat((torch.ones_like(raw[..., :1]), raw[..., 1:]), -1)
    v = direction * torch.rsqrt(direction.square().sum(-1, keepdim=True))
    terminal, mean = affine(rate * dt)
    h = torch.zeros_like(m[:, 0])
    values = []
    for center, u, f, p in zip(*(z.unbind(1) for z in (m, v, terminal, mean)), strict=True):
        e = reflect(h - center, u)
        values.append(center + reflect(p * e, u))
        h = center + reflect(f * e, u)
    return h, torch.stack(values, 1)


class Reflection(Integrator):
    def forward(self, x, dt):
        c, r, t = self.net(x).chunk(3, -1)
        m = c.tanh()
        rate = 0.1 + 12 * (r - 1.7).sigmoid() + (0.05 + 12 * (t - 1.1).sigmoid()) * m.square()
        return rotated(m, rate, t, dt)[1]


class Sensor(Flow):
    def __init__(self, width, rule):
        nn.Module.__init__(self)
        cell = Reflection if rule == "reflect" else Integrator
        self.measure = cell(width, rule=rule)

    def forward(self, x, dt):
        return self.measure(x, STEP * dt)


class Context(StateReadout):
    def __init__(self, width, view, rule):
        if view not in ("event", "norm", "linear", "local"):
            raise ValueError(view)
        context = "point" if view == "local" else "event"
        PathModel.__init__(self, context + "_affine", width, features=2)
        self.residual = view == "event"
        self.cell = Sensor(width, rule)
        if view in ("linear", "local"):
            self.head = self.head[-1]
            self.head.bias = None

    def forward(self, x):
        if self.residual:
            return PathModel.forward(self, x)
        return super().forward(x)


def model(task, width, *, kind):
    if not isinstance(task, MeanTask):
        raise ValueError("Expected a mean response task")
    view, rule = kind.split("_", 1)
    if view in ("direct", "mlp") and rule == "reflect":
        net = Direct(width, rule, view == "mlp")
        # Preserve initialization of both the direct encoder and the readout across arms.
        cell = Reflection(width, rule=rule, direct=True)
        cell.net = net.cell.net
        net.cell = cell
        return net
    return Context(width, view, rule)
