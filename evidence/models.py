"""Inject signed evidence into bounded posterior coordinates or an affine memory."""

import torch
from torch import nn
from torch.nn import functional as F

from extension.flow import PathModel
from harness.models import _TimedCell
from . import Filtering

RULES = ("feedback", "bounded", "linear", "sum")


def filter_path(amount, decay, rule):
    if rule == "sum":
        return torch.tanh(amount.cumsum(1))
    if rule not in RULES:
        raise ValueError(rule)
    if rule == "feedback":
        # Two nonnegative masses avoid cancellation in 1 + prior * tanh(amount).
        plus, minus = torch.sigmoid(2 * amount), torch.sigmoid(-2 * amount)
        h = torch.zeros_like(amount[:, 0])
        history = []
        for a, p, m in zip(decay.unbind(1), plus.unbind(1), minus.unbind(1), strict=True):
            prior = a * h
            pos = (1 + prior) * p
            neg = (1 - prior) * m
            h = (pos - neg) / (pos + neg)
            history.append(h)
        return torch.stack(history, 1)
    if rule == "bounded":
        amount = amount.tanh()
        decay = decay * (1 - amount.abs())
    h = torch.zeros_like(amount[:, 0])
    history = []
    for a, v in zip(decay.unbind(1), amount.unbind(1), strict=True):
        h = a * h + v
        history.append(h)
    out = torch.stack(history, 1)
    return out.tanh() if rule == "linear" else out


class Evidence(nn.Module):
    def __init__(self, mapping, rule):
        super().__init__()
        self.rule = rule
        self.map = mapping

    def forward(self, u, dt):
        rate, value = self.map(u).chunk(2, -1)
        return filter_path(value * dt.sqrt(), (-F.softplus(rate) * dt).exp(), self.rule)


class Controller(nn.Module):
    def __init__(self, width, kind, rule):
        super().__init__()
        self.rule = rule
        out = 1 if rule == "sum" else 2
        if kind == "table":
            self.table = nn.Parameter(torch.zeros(4, out))
        else:
            self.net = PathModel("token_" + kind, width, features=5, outputs=out)

    def coefficients(self, x):
        keys = x[..., :4]
        if hasattr(self, "table"):
            return 4 * (keys @ self.table)
        return self.net(torch.cat((keys, x[..., -1:]), -1))

    def forward(self, x):
        c = self.coefficients(x)
        decay = None if self.rule == "sum" else (-F.softplus(c[..., 1:]) * x[..., -1:]).exp()
        return filter_path(c[..., :1] * x[..., 5:6], decay, self.rule)


def model(task, width, *, kind, rule=None):
    if not isinstance(task, Filtering):
        raise ValueError("Expected a filtering task")
    if rule is not None:
        if rule not in RULES or kind not in ("table", "swiglu", "cfc", "liquid", "gru"):
            raise ValueError((kind, rule))
        return Controller(width, kind, rule)
    if kind in ("feedback", "bounded", "linear"):
        net = PathModel("token_affine", width, features=7)
        # Same MLP initialization and tensor shapes as the original affine cell.
        net.cell = _TimedCell(Evidence(net.cell.map, kind))
        return net
    if kind == "flat":
        net = PathModel("token_swiglu", width, features=7)
        net.slopes.zero_()
        return net
    return PathModel("token_" + kind, width, features=7)
