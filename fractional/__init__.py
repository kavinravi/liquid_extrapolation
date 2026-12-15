"""Fixed-rate training with different ways to evaluate the same learned state transition."""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from extension import paths, structured
from extension.flow import STEP
from harness import TASKS, Task
from latent import summarize
from retime import TimedGRU, gain

RULES = ("fixed", "power", "odds", "blend", "remainder", "quadratic", "cubic", "halves")


def response(system, x):
    if system == "duffing":
        return structured.duffing(x, substeps=32)
    return paths.observe(system, x, substeps=12)


@dataclass(frozen=True)
class Fixed(Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        system = self.name.removeprefix("fixed_")
        offset = 1_770_000_000 + 4 * (seed if case_seed is None else case_seed)
        bank = {}

        def add(key, x, multiple):
            z = x.clone()
            z[..., 2] = STEP * multiple
            bank[key] = z.float(), response(system, z).float()

        if train_size:
            add("train", paths.controls(train_size, 24, 1, 1_770_000_000 + 4 * seed), 1)
        add("id", paths.controls(eval_size, 24, 1, offset + 1), 1)
        x = paths.controls(eval_size, 96, 1, offset + 2)
        t = (x[..., 2] - 0.18) * 12.5 + 0.25
        for key, dt in (("short", 0.5), ("extended", 1.5), ("double", 2.0), ("mixed", t[:, :24])):
            add(key, x[:, :24], dt)
        add("long", x, t)
        return bank


@contextmanager
def installed():
    tasks = {
        "fixed_" + s: Fixed("fixed_" + s, "paths", 3, 1, "extended", "rmse", STEP)
        for s in structured.SYSTEMS
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


def model(task, width, *, kind, local=False):
    net = structured.StateReadout(("local" if local else "linear") + "_" + kind, width)
    if kind == "gru":
        del net.time_vector
        net.cell = TimedGRU(net.cell, 1.0, "unit")
    return net


def interpolate(h, t, d1, d2, d3=None):
    """Newton interpolation of consecutive learned increments at 0, 1, 2 and optionally 3."""
    z = h + t * d1 + (t * (t - 1) / 2) * (d2 - d1)
    if d3 is not None:
        z = z + (t * (t - 1) * (t - 2) / 6) * (d3 - 2 * d2 + d1)
    return z


class Fractional(nn.Module):
    def __init__(self, cell, rule):
        super().__init__()
        if rule not in RULES:
            raise ValueError(rule)
        self.cell, self.rule = cell, rule

    def forward(self, x, dt):
        if not ((dt >= 0) & (dt <= 2)).all():
            raise ValueError("This comparison supports intervals from zero through two steps")
        cell, rule = self.cell, self.rule
        h = torch.zeros_like(x[:, 0])
        unit = "power"
        if isinstance(cell, TimedGRU):
            g = cell.gru
            x = F.linear(x, g.weight_ih_l0, g.bias_ih_l0)
            unit = "unit"
        elif cell.mode == "affine":
            x = cell.map(x)
        states = []
        for token, t in zip(x.unbind(1), dt.unbind(1), strict=True):

            def delta(at, scale=1.0, method=unit):
                if isinstance(cell, TimedGRU):
                    r, z, n = token.chunk(3, -1)
                    p, q, b = F.linear(at, g.weight_hh_l0, g.bias_hh_l0).chunk(3, -1)
                    target = torch.tanh(n + (r + p).sigmoid() * b)
                    logit = z + q
                    mix = gain(logit, scale, method)
                    if method != unit:
                        mix = torch.where(scale == 1, gain(logit, 1.0, unit), mix)
                else:
                    params = (
                        cell.map(torch.cat((token, at), -1)) if cell.mode == "liquid" else token
                    )
                    rate, value = params.chunk(2, -1)
                    target = value.tanh()
                    mix = -torch.expm1(-F.softplus(rate) * scale)
                    if method == "odds":
                        mix = torch.where(scale == 1, mix, gain(-rate, scale, method))
                return mix * (target - at)

            if rule == "fixed":
                h = h + delta(h)
            elif rule in ("power", "odds"):
                h = h + delta(h, t, rule)
            elif rule == "halves":
                mid = h + delta(h, t / 2, "power")
                h = mid + delta(mid, t / 2, "power")
            elif rule == "remainder":
                mid = h + delta(h, t.clamp_max(1), "power")
                h = mid + delta(mid, (t - 1).clamp_min(0), "power")
            else:
                d1 = delta(h)
                d2 = delta(h + d1)
                if rule == "blend":
                    h = h + t.clamp_max(1) * d1 + (t - 1).clamp_min(0) * d2
                else:
                    d3 = delta(h + d1 + d2) if rule == "cubic" else None
                    h = interpolate(h, t, d1, d2, d3)
            states.append(h)
        return torch.stack(states, 1)
