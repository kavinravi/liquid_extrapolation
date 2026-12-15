"""Common oscillator inputs, two fresh rate functions and matched one/two-pass controls."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import keyed
from harness import TASKS
from keyed import Recall, SIZE
from keyed.models import Retrieve, model as base
from phase import LAWS
from phase.models import energy, integrate
from routing import Projected, model as routed

SYSTEMS = (*LAWS, "wave", "log", "turn")
original = keyed.evaluate


def evaluate(x, law):
    if law not in ("log", "turn"):
        return original(x, law)
    z = np.zeros(len(x), complex)
    y = []
    for u, h in keyed.commands(x).astype(float).transpose(1, 2, 0):
        p = abs(z - u) ** 2
        f = 1 + 0.8 * np.log1p(2 * p) if law == "log" else 1.05 + 0.35 * p + 0.16 * np.sin(6 * p)
        z = u + (z - u) * np.exp(1j * h * f)
        y.append(z.real)
    return np.stack(y, 1)


@contextmanager
def installed():
    tasks = {
        "recall_" + k: Recall("recall_" + k, "paths", keyed.WIDTH, 1, "change", "terminal", 0.1875)
        for k in SYSTEMS
    }
    with (
        keyed.installed(),
        patch.dict(TASKS, tasks, clear=True),
        patch.object(keyed, "evaluate", evaluate),
    ):
        yield


class Sharp(Retrieve):
    def read(self, x):
        if x.size(1) <= SIZE:
            return torch.zeros_like(x[..., :1])
        keys = x[:, :SIZE, :SIZE]
        memory = keys.transpose(1, 2) @ x[:, :SIZE, SIZE : SIZE + 1]
        q = x[:, SIZE:, :SIZE]
        command = q @ ((128 * self.score).softmax(-1) @ memory)
        return torch.cat((torch.zeros_like(x[:, :SIZE, :1]), command * x[:, SIZE:, -2:-1]), 1)


class Estimate(nn.Module):
    def __init__(self, law, passes):
        super().__init__()
        self.law = law
        self.passes = passes

    def forward(self, x):
        c, dt = x.chunk(2, -1)
        w, g = self.law.raw.unbind(0)
        p = c.square()
        for k in range(self.passes):
            rate = 1 + 2 * w + (0.65 + 4 * g) * p + self.law.extra(p)
            state = integrate(c, rate, torch.zeros_like(rate), dt, "input")
            if k + 1 < self.passes:
                previous = torch.cat((torch.zeros_like(state[:, :1]), state[:, :-1]), 1)
                p = energy(previous, c)
        return state[..., :1]


def model(task, width, *, kind, rule="energy", read="projected"):
    if read not in ("soft", "sharp", "projected") or rule not in ("input", "scan", "energy"):
        raise ValueError("Invalid ablation")
    if kind in ("hybrid", "single"):
        net = base(task, width, kind=kind, rule=rule)
    elif kind == "basis":
        net = routed(task, width, kind=kind, projected=False)
        if rule != "energy":
            net.net = Estimate(net.net, 1 if rule == "input" else 2)
    elif kind in ("rational", "warp", "flex", "swiglu", "gru", "liquid") and rule == "energy":
        net = routed(task, width, kind=kind, projected=False)
    else:
        raise ValueError("Invalid motion")
    if read == "soft":
        return net
    return (Sharp if read == "sharp" else Projected)(net.net)
