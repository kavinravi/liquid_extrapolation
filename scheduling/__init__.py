"""Test whether autonomous forecasts let a planner choose the order of three holds."""

from contextlib import contextmanager
from itertools import permutations
from unittest.mock import patch

import numpy as np
import torch

from harness import TASKS, evaluation
from plants import DESIGNS, Plant, scores, simulate
from src.tasks import DIMS
from study.models import CLOCK

ORDERS = np.array(list(permutations([-1, 0, 1])))
GRIDS = ("id", "longer", "equal", "uneven")


def schedules(law, view, seed, n, case_seed=None):
    rng = np.random.default_rng([68304, seed if case_seed is None else case_seed])
    prefix = rng.uniform(-1, 1, (n, 8))
    modes = rng.integers(0, 2, (n, 8))
    duration = rng.uniform(0.175, 0.325, (n, 8))
    center = rng.uniform(-0.3, 0.3, (n, 1, 1))
    half = rng.uniform(0.45, 0.7, (n, 1, 1))
    commands = (center + half * ORDERS).reshape(n * 6, 3)
    setting = rng.integers(0, 2, (n, 1)).repeat(6, 0).repeat(3, 1)
    q = rng.random((n, 1)).repeat(6, 0).repeat(3, 1)
    # Every eighth of a duration is represented exactly in the stored binary32 inputs.
    dt = np.round((0.56 + 0.08 * q) * 2**20) / 2**20
    frac = rng.choice([0.125, 0.875], (n, 3)).repeat(6, 0)

    def build(end, parts):
        def join(x, y):
            return np.concatenate([x.repeat(6, 0), y], 1).astype("f").astype(float)

        return simulate(
            law,
            view,
            seed,
            join(prefix, commands.repeat(parts, 1)),
            join(modes, setting.repeat(parts, 1)),
            join(duration, end),
        )

    data = {"id": build(0.22 + 0.06 * q, 1), "longer": build(dt, 1)}
    for k, first in (("equal", dt / 2), ("uneven", dt * frac)):
        steps = np.stack([first, dt - first], axis=2).reshape(n * 6, 6)
        data[k] = build(steps, 2)
        x, y = data[k]
        endpoint = data["longer"][1][:, 8:]
        torch.testing.assert_close(y[:, 9::2], endpoint, atol=3e-7, rtol=2e-6)
        # Use one target for each decision, including when quadrature differs in the last bit.
        y[:, 9::2] = endpoint
        x[:, 10::2, : y.size(2)] = endpoint[:, :-1]
    return data


def decisions(forecasts, truth):
    """Aim once at each true endpoint. The action sees forecasts and the requested scalar only."""
    p = forecasts.double().reshape(-1, 6)
    y = truth.double().reshape(-1, 6)
    if p.shape != y.shape or not (torch.isfinite(p).all() and torch.isfinite(y).all()):
        raise ValueError("Invalid command alternatives")
    span = y.amax(1) - y.amin(1)
    if (span <= 0).any():
        raise ValueError("No resolution between alternatives")
    choices = (y[:, :, None] - p[:, None, :]).abs().argmin(2)
    loss = (y - y.gather(1, choices)).abs()
    return dict(
        missed=(choices != torch.arange(6, device=choices.device)).double().mean().item(),
        regret=(loss / span[:, None]).mean().item(),
        absolute=loss.mean().item(),
        outside=(loss > 0.05 * span[:, None]).double().mean().item(),
        span=span.mean().item(),
        collisions=(y.sort(1).values.diff(dim=1) == 0).any(1).double().mean().item(),
    )


class Schedule(Plant):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        _, law, view = self.name.split("_")
        bank = super().batches(seed, eval_size, train_size, case_seed=case_seed)
        extra = schedules(law, view, seed, eval_size, case_seed)
        return bank | {"choose_" + k: v for k, v in extra.items()}


def measure(pred, y, path):
    result = scores(pred, y, path)
    if y.shape[1] in (11, 14):
        result.update(decisions(path[:, -1, 0], y[:, -1, 0]))
    return result


@contextmanager
def installed():
    tasks = {}
    for design in DESIGNS:
        n = "schedule_" + design
        obs = 2 if design.endswith("visible") else 1
        inputs = obs + 2 + int(design.startswith("exchange_"))
        tasks[n] = Schedule(n, "core", inputs, obs, "longer", "rollout", 0.25)
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {k: (t.input_dim, t.output_dim) for k, t in tasks.items()}),
        patch.dict(CLOCK, {k: t.dt_scale for k, t in tasks.items()}),
        patch.object(evaluation, "core_metrics", measure),
    ):
        yield
