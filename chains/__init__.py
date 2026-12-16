"""Vary visibility and reset strength. Test a new third-order response family."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

import observables
import plants
from harness import TASKS, evaluation
from src.tasks import DIMS
from study.models import CLOCK

READINGS = ("first", "second", "third", "average", "difference", "reset")
TASK_NAMES = tuple(
    f"responsecurve_{law}_{view}"
    for law in ("lag", "valve", "chain")
    for view in (
        READINGS
        if law == "chain"
        else ("keep75", "keep85", "keep95", "keep100", "half", "reset100")
    )
)


def hold(state, u, dt, k):
    """Exact three equal-rate lags, with u constant on the interval."""
    s = k * dt
    e = np.exp(-s)
    x, y, z = state - u
    return u + e * np.stack((x, y + s * x, z + s * y + 0.5 * s * s * x))


def read(state, view):
    x, y, z = state
    if view == "average":
        return (x + z) / 2
    if view == "difference":
        return y - z
    return state[{"first": 0, "second": 1, "third": 2, "reset": 1}[view]]


def simulate(law, view, seed, u, m, dt):
    if law != "chain" and view != "half":
        return observables.simulate(law, view, seed, u, m, dt)
    if law == "chain":
        k = np.random.default_rng([89502, seed]).uniform(2, 4)
        state = np.zeros((3, len(u)))
    else:
        a, b = observables.rates(seed)
        y = z = np.zeros(len(u))
    result = []
    for j, (drive, t) in enumerate(zip(u.T, dt.T, strict=True)):
        change = drive != u[:, max(j - 1, 0)]
        if law == "chain":
            if view == "reset":
                state = np.where(change, state[1], state)
            state = hold(state, drive, t, k)
            result.append(read(state, view))
        else:
            z = np.where(change, (y + z) / 2, z)
            y, z = plants.advance(law, y, z, drive, 0, t, a, b)
            result.append(y)
    truth = np.stack(result, 1).astype("f")
    earlier = np.roll(truth, 1, axis=1)
    earlier[:, 0] = 0
    x = np.stack((earlier, u, dt), -1).astype("f")
    return torch.from_numpy(x), torch.from_numpy(truth[..., None])


@contextmanager
def installed():
    tasks = {
        t: plants.Plant(t, "core", 3, 1, "longer", "rollout", 0.25) for t in TASK_NAMES
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {k: (3, 1) for k in tasks}),
        patch.dict(CLOCK, {k: 0.25 for k in tasks}),
        patch.object(plants, "simulate", simulate),
        patch.object(evaluation, "core_metrics", plants.scores),
    ):
        yield
