"""Hidden motion under held commands in the common development harness."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from basisfit import Basis
from dwell import Carry, Interval
from extension import paths
from harness import TASKS
from harness.storage import require
from retime import TimedGRU
from src.tasks import DIMS
from study.models import CLOCK, Relaxation
from .cells import Rate, RULES, carry
from .data import TASK_NAMES, Stick, summarize


@contextmanager
def installed():
    tasks = {n: Stick(n, "paths", 3, 1, "far", "terminal", 0.25) for n in TASK_NAMES}
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {n: (5, 1) for n in tasks}),
        patch.dict(CLOCK, {n: 0.25 for n in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


class Gated(Carry):
    """Put existing full-state controls under the same local clock and readout."""

    def __init__(self, d, kind, steps):
        nn.Module.__init__(self)
        self.steps = steps
        self.state = (
            TimedGRU(nn.GRU(d, d, batch_first=True), 1, "power")
            if kind == "power"
            else Relaxation(d, kind)
        )
        self.read = nn.Linear(d, d)
        self.down = nn.Linear(d, d, bias=False)

    def forward(self, local, context, dt):
        n = self.steps
        if n > 1:
            local, dt = local.repeat_interleave(n, 1), dt.repeat_interleave(n, 1) / n
        state = self.state(local, dt)[:, n - 1 :: n]
        return self.down(F.silu(self.read(context)) * state)


class Predictor(nn.Module):
    def __init__(self, task, width, *, cell, interval=False, last=False, steps=1):
        super().__init__()
        require(
            steps == 1
            or (steps == 4 and interval and cell in ("power", "liquid", "frozen")),
            "Unsupported substeps",
        )
        if not interval:
            require(not last, "Placement control uses the interval model")
            if cell == "power":
                cell = dict(factory="retime:retime", kwargs=dict(rule="power"))
            self.model = Basis(task, width, spec=cell)
        else:
            special = cell in RULES or cell in ("power", "liquid")
            self.model = Interval(
                task,
                width,
                rates="command",
                cell="lag" if special else cell,
                both=not last,
            )
            if special:
                net = self.model.encoder
                for block in (net.last,) if last else (net.last, net.first):
                    if cell in RULES:
                        new = Rate(width, cell, steps)
                        new.load_state_dict(block.sub.state_dict())
                        block.sub = new
                    else:
                        block.sub = Gated(width, cell, steps)
        self.model.output = nn.Linear(self.model.output.in_features, 1)

    def forward(self, x):
        return self.model.features(x)


class Local(nn.Module):
    """Remove attention. The final context and coefficients see only this command."""

    def __init__(self, task, width, *, cell):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width), nn.LayerNorm(width)
        )
        self.cell = Rate(width, cell) if cell in RULES else Carry(width, cell)
        self.read = nn.Linear(width, 1)

    def forward(self, x):
        local = self.embed(x[..., :2])
        return self.read(self.cell(local, local, x[..., 2:] / 0.25))


class Physical(nn.Module):
    """A convex bank with the center fixed to the command and no attention."""

    def __init__(self, task, width, *, cell):
        super().__init__()
        require(cell in ("viscous", "adaptive", "instant"), "Unknown operator")
        self.cell = cell
        self.radius = nn.Parameter(torch.linspace(-2, 1, width))
        self.mix = nn.Parameter(torch.zeros(width))
        if cell != "instant":
            self.speed = nn.Parameter(torch.rand(2, width) * 2)

    def forward(self, x):
        center, m, dt = x.split(1, -1)
        center = center.expand(-1, -1, len(self.radius))
        a = (
            1
            if self.cell == "instant"
            else F.softplus(self.speed[0] + m * self.speed[1])
        )
        a = a * torch.ones_like(center)
        b = self.radius.expand_as(center)
        if self.cell == "adaptive":
            b = -0.65 * a * b.sigmoid()
        state = carry(center, a, b, dt / 0.25, self.cell)
        return state @ self.mix.softmax(0)[:, None]
