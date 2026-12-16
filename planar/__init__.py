"""Blind scalar forecasts on coupled autonomous flows in a periodic square."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

import readouts as r
import torus
from harness import TASKS

FAMILIES = torus.FAMILIES
DIRECTIONS = torus.DRIFTS


def system(seed, family, drift):
    return (
        torus.system(seed, family, drift),
        torus.system(seed + 200000, family, drift),
        r.system(seed, "ripple")[2],
    )


def simulate(x, law, tol=2e-10):
    """Count adjacent repetitions as one physical interval. Integrate both axes in binary64."""
    z = x[:, 0, :2].astype(float)
    a = x[..., 2].astype(int)
    group = np.cumsum(a[:, 1:] != a[:, :-1], axis=1)
    group = np.pad(group, ((0, 0), (1, 0)))
    t = np.zeros((len(a), group.max() + 1))
    np.add.at(t, (np.arange(len(a))[:, None], group), x[..., 4])
    for j, row in enumerate(t.T):
        for i in (0, 1):
            ix = (row > 0) & ((a[:, 0] + j) % 2 == i)
            if not ix.any():
                continue
            source = z[ix, :: 1 - 2 * i]
            dt = row[ix]
            spec = law[i]
            delta = (
                torus.analytic(source, dt, spec)
                if spec[0] == "shear"
                else torus.integrate(source, dt, spec, tol)
            )
            delta[:, 0] += dt
            z[ix] += delta[:, :: 1 - 2 * i]
    return z, r.observe(z, law[2])


class Task(r.ReadoutTask):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed not in (None, seed):
            raise ValueError("Each draw includes one system")
        _, family, drift = self.name.split("_")
        law = system(seed, family, drift)
        bank = {}
        for k in r.SPLITS:
            n = train_size if k == "train" else eval_size
            if n:
                x = r.generate(seed, k, n)
                y = np.zeros((*x.shape[:2], 1), np.float32)
                y[:, -1, 0] = (
                    simulate(x, law)[1] if k != "fine" else bank["mixed"][1][:, -1, 0].numpy()
                )
                bank[k] = torch.from_numpy(x), torch.from_numpy(y)
        return bank


@contextmanager
def installed():
    tasks = {
        name: Task(name, "measured", 5, 1, "switch", "rmse")
        for f in FAMILIES
        for d in DIRECTIONS
        for name in [f"planar_{f}_{d}"]
    }
    with r.installed(), patch.dict(TASKS, tasks, clear=True):
        yield
