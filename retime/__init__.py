"""A GRU ablation that changes only the scalar law for elapsed time."""

import torch
from torch import nn
from torch.nn import functional as F

from harness import build_model
from src.models import CfC


def gain(logit, t, rule):
    if rule == "unit":
        return (-logit).sigmoid()
    if rule == "power":
        return -torch.expm1(-F.softplus(-logit) * t)
    p = (-logit).sigmoid()
    if rule == "linear":
        return t * p
    if rule == "odds":
        return t * p / (logit.sigmoid() + t * p).clamp_min(torch.finfo(p.dtype).tiny)
    raise ValueError(rule)


class TimedGRU(CfC):
    def __init__(self, gru, clock, rule):
        nn.Module.__init__(self)
        self.gru, self.clock, self.rule = gru, clock, rule

    def forward(self, x, dt):
        g = self.gru
        inputs = F.linear(x, g.weight_ih_l0, g.bias_ih_l0)
        h = torch.zeros_like(x[:, 0])
        states = []
        for token, t in zip(inputs.unbind(1), (dt / self.clock).unbind(1), strict=True):
            r, z, n = token.chunk(3, -1)
            u, v, w = F.linear(h, g.weight_hh_l0, g.bias_hh_l0).chunk(3, -1)
            proposal = torch.tanh(n + (r + u).sigmoid() * w)
            h = h + gain(z + v, t, self.rule) * (proposal - h)
            states.append(h)
        return torch.stack(states, dim=1)


def retime(task, width, *, rule):
    if task.family != "core":
        raise ValueError("Expected the standard residual Transformer")
    net = build_model(task, "gru", width)
    net.last.sub = TimedGRU(net.last.sub, task.dt_scale, rule)
    return net
