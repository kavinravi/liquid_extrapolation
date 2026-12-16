"""Learn responses to command paths. Fit their combination to a new calibration."""

import math

import torch
from torch import nn

from contexts import COUNT, META, Prompt
from study.models import Relaxation


def combine(prefix, query, measured, rule):
    """Prefix and query are features of commands alone. Return the calibrated response."""
    if rule == "ridge":
        # Double precision protects the small solve for nearly collinear trajectories.
        a, b = prefix.double(), query.double()
        gram = (a @ a.transpose(1, 2)) / a.shape[-1]
        eye = torch.eye(a.shape[1], dtype=gram.dtype, device=gram.device)
        beta = torch.linalg.solve(gram + 0.001 * eye, measured.double())
        w = a.transpose(1, 2) @ beta / a.shape[-1]
        return (b @ w).to(prefix.dtype)
    if rule == "match":
        mse = (prefix - measured).square().mean(1)
        w = torch.softmax(-mse / (2 * 0.04**2), -1)
        return query @ w[..., None]
    raise ValueError(rule)


class Basis(nn.Module):
    def __init__(self, task, width, *, spec, rule="ridge"):
        super().__init__()
        self.rule = rule
        self.plain = spec if spec in ("standalone_gru", "standalone_liquid") else None
        if self.plain == "standalone_gru":
            d = round(1.5 * width)
            self.encoder = nn.GRU(3, d, num_layers=2, batch_first=True)
        elif self.plain == "standalone_liquid":
            d = round(math.sqrt(10 / 3) * width)
            self.lift = nn.Linear(3, d)
            self.encoder = Relaxation(d, "liquid")
        else:
            d = width
            self.encoder = Prompt(task, width, spec=spec).net
            self.encoder.head[-1] = nn.Identity()
        self.output = nn.Linear(d, 16)

    def features(self, commands):
        if self.plain == "standalone_gru":
            hidden = self.encoder(commands)[0]
        elif self.plain == "standalone_liquid":
            hidden = self.encoder(self.lift(commands), commands[..., -1:] / 0.25)
        else:
            u = commands[..., :2]
            hidden = self.encoder(
                torch.cat((u, torch.zeros_like(u), commands[..., 2:]), -1)
            )
        return self.output(hidden)

    def forward(self, x):
        past = x[:, 0, :META].reshape(len(x), COUNT, 4)
        commands = past[..., [0, 1, 3]]
        query = x[..., META:]
        if query.shape[1] == COUNT:
            prefix, response = self.features(torch.cat((commands, query), 0)).chunk(
                2, 0
            )
        else:
            prefix, response = self.features(commands), self.features(query)
        return combine(prefix, response, past[..., 2:3], self.rule)
