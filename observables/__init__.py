"""Hold the first command response fixed and vary memory across command changes."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

import plants
from harness import TASKS, evaluation
from src.tasks import DIMS
from study.models import CLOCK


DESIGNS = tuple(
    f"mixsensor_{law}_{mode}{pct}"
    for law in ("lag", "valve")
    for pct in (0, 25, 50, 75, 100)
    for mode in ("keep", "reset")
    if mode == "keep" or (pct and (pct != 50 or law != "lag"))
)


def rates(seed):
    b = np.random.default_rng([69501, seed]).uniform(0.9, 1.6)
    return 2 * b, b


def simulate(law, view, seed, u, m, dt):
    reset = view.startswith("reset")
    weight = int(view.removeprefix("reset" if reset else "keep")) / 100
    if law not in ("lag", "valve") or not 0 <= weight <= 1:
        raise ValueError((law, view))
    a, b = rates(seed)
    y = z = w = np.zeros(len(u))
    sequence = []
    for j, (drive, step) in enumerate(zip(u.T, dt.T, strict=True)):
        if reset and j:
            # Splitting a command without changing it never resets the hidden coordinate.
            change = drive != u[:, j - 1]
            y = np.where(change, w, y)
            z = np.where(change, w, z)
        y, z = plants.advance(law, y, z, drive, 0, step, a, b)
        w = weight * y + (1 - weight) * z
        sequence.append(w)
    truth = np.asarray(sequence, dtype="f").T.copy()
    lagged = np.roll(truth, 1, axis=1)
    lagged[:, 0] = 0
    x = np.stack((lagged, u, dt), axis=2).astype("f")
    return torch.from_numpy(x), torch.from_numpy(truth[..., None])


@contextmanager
def installed():
    tasks = {
        t: plants.Plant(t, "core", 3, 1, "longer", "rollout", 0.25) for t in DESIGNS
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {k: (3, 1) for k in tasks}),
        patch.dict(CLOCK, {k: 0.25 for k in tasks}),
        patch.object(plants, "simulate", simulate),
        patch.object(evaluation, "core_metrics", plants.scores),
    ):
        yield
