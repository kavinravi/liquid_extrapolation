"""Switch the variable that sets the angular velocity. All outputs are free rollouts."""

import torch
from torch import nn

from extension.flow import Flow, PathModel, STEP
from extension.structured import StateReadout
from phase import PhaseTask

RULES = ("input", "energy", "scan")


def energy(state, c):
    q, v = state.chunk(2, -1)
    return (q - c).square() + v.square()


def integrate(c, w, g, dt, rule, saturation=0.0):
    if rule not in RULES:
        raise ValueError(rule)
    if rule == "scan":
        guess = integrate(c, w, g, dt, "input", saturation)
        previous = torch.cat((torch.zeros_like(guess[:, :1]), guess[:, :-1]), 1)
        term = energy(previous, c)
    elif rule == "input":
        term = c.square()
    if rule != "energy":
        w = w + g * term / (1 + saturation * term)
    h = c.new_zeros(len(c), c.shape[-1] * 2)
    path = []
    for center, rate, gain, s in zip(*(x.unbind(1) for x in (c, w, g, dt)), strict=True):
        if rule == "energy":
            p = energy(h, center)
            rate = rate + gain * p / (1 + saturation * p)
        angle = rate * s
        a, b = angle.cos(), angle.sin()
        q, v = h.chunk(2, -1)
        e = q - center
        h = torch.cat((center + a * e - b * v, a * v + b * e), -1)
        path.append(h)
    return torch.stack(path, 1)


class Direct(nn.Module):
    def __init__(self, task, width, *, rule, bank=False, head="linear", saturate=False):
        super().__init__()
        if not isinstance(task, PhaseTask) or rule not in RULES or width % 2 or width < 2:
            raise ValueError("Expected a phase task and even width")
        self.rule = rule
        count = width // 2 if bank else 1
        self.raw = nn.Parameter(0.07 * torch.randn(2, count))
        self.sat = nn.Parameter(torch.zeros(count)) if saturate else None
        self.head = None
        self.product = None
        if not bank and head != "linear":
            raise ValueError("Nonlinear readouts require a bank")
        if bank:
            self.head = nn.Linear(width, 1, bias=False)
            if head == "square":
                self.product = nn.Linear(width, width, bias=False)
            elif head == "mlp":
                self.head = nn.Sequential(
                    nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, 1)
                )
            elif head != "linear":
                raise ValueError(head)

    def forward(self, x):
        c = x[..., :1].expand(-1, -1, self.raw.shape[1])
        a, b = self.raw.unbind(0)
        w = (1 + 2 * a).expand_as(c)
        g = (0.65 + 4 * b).expand_as(c)
        saturation = 0.0 if self.sat is None else 2 * torch.sigmoid(self.sat - 1.4)
        z = integrate(c, w, g, x[..., 1:], self.rule, saturation)
        if self.head is None:
            return z[..., :1]
        if self.product is not None:
            z = z + z * self.product(z)
        return self.head(z)


class Cell(nn.Module):
    def __init__(self, width, *, rule):
        super().__init__()
        if width % 2 or width < 2 or rule not in RULES:
            raise ValueError(rule)
        self.rule = rule
        mid = round(2.4 * width)
        self.net = nn.Sequential(nn.Linear(width, mid), nn.SiLU(), nn.Linear(mid, 3 * width // 2))

    def forward(self, x, dt):
        c, w, g = self.net(x).chunk(3, -1)
        return integrate(c.tanh(), 1 + 1.5 * w.tanh(), 0.65 + 2.25 * g.tanh(), dt, self.rule)


class EventCell(Flow):
    def __init__(self, width, rule):
        nn.Module.__init__(self)
        self.model = Cell(width, rule=rule)

    def forward(self, x, dt):
        return self.model(x, STEP * dt)


class Event(StateReadout):
    def __init__(self, task, width, *, rule, point=False):
        if not isinstance(task, PhaseTask):
            raise ValueError("Expected a phase task")
        PathModel.__init__(self, ("point" if point else "event") + "_affine", width, features=2)
        self.cell = EventCell(width, rule)
        self.head = self.head[-1]
        self.head.bias = None


def token(task, width, *, kind):
    if not isinstance(task, PhaseTask):
        raise ValueError("Expected a phase task")
    return PathModel("token_" + kind, width, features=2)
