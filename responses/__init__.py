"""Train the same feedforward replacements to forecast complete response curves."""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import torch
from torch import nn

from extension import paths
from harness import TASKS, build_model
from src.tasks import DIMS
from study.models import CLOCK
from transients import ArrayTask, scores


class Curve(ArrayTask):
    def batches(self, *args, **kwargs):
        bank = super().batches(*args, **kwargs)
        result = {}
        for k, (x, y) in bank.items():
            initial = x[:, :1, :16]
            result[k] = torch.cat([initial.expand_as(y), x[..., 16:]], -1), y - initial
        return result


def summary(raw, truth):
    values = {}
    for k, target in truth.items():
        p, y = map(torch.from_numpy, (raw[k], target))
        row = scores(p, y, p)
        row["rmse"] = row.pop("rollout")
        row.pop("one")
        row["zero"] = y.double().square().mean().sqrt().item()
        values[k] = row
    return values


@contextmanager
def installed():
    names = [
        "response_" + mix + suffix
        for mix in ("co", "methane")
        for suffix in ("", "_cal")
    ]
    tasks = {k: Curve(k, "paths", 19, 16, "id", "event", 0.25) for k in names}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (22, 16) for n in names}),
        patch.dict(CLOCK, {n: 0.25 for n in names}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summary),
    ):
        yield


class Direct(nn.Module):
    def __init__(self, task, width, *, spec, features):
        super().__init__()
        if features not in ("plain", "elapsed", "known"):
            raise ValueError(features)
        self.net = build_model(replace(task, family="core", input_dim=22), spec, width)
        if not getattr(self.net, "regression", False):
            raise TypeError("Expected a residual Transformer")
        self.net.regression = (
            False  # Use its direct linear readout for changes since the start.
        )
        self.features = features

    def forward(self, x):
        old = x[:, :1, 16:18].expand_as(x[..., 16:18])
        dt = x[..., -1:]
        # Each task has a single change. All of these features are causal.
        time = dt.cumsum(1) / 6
        if self.features != "known":
            old = torch.zeros_like(old)
        if self.features == "plain":
            time = torch.zeros_like(time)
        v = torch.cat((x[..., :18], old, time, dt), -1)
        return self.net(v)
