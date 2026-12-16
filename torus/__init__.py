"""Independent fully observed periodic velocities in the original physical coordinates."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from scipy.integrate import solve_ivp

import orbits
from harness import TASKS

FAMILIES = ("shear", "cells", "coupled", "vortices")
DRIFTS = ("unit", "oblique")
TAU = 2 * np.pi


def system(seed, family, drift):
    if family not in FAMILIES or drift not in DRIFTS:
        raise ValueError((family, drift))
    rng = np.random.default_rng([46011, seed])
    c = 1.0 + rng.choice([-1.0, 1.0]) * rng.uniform(0.12, 0.22)
    d = rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.14)
    if drift == "unit":
        c, d = 1.0, 0.0
    phase = rng.random((4, 2))
    w = rng.uniform(0.85, 1.15, 4)
    return family, c, d, phase, w


def field(x, y, law):
    family, c, d, phase, w = law
    u, v = TAU * (x + phase[0, 0]), TAU * (y + phase[0, 1])
    if family == "shear":
        velocity = sum(
            a * w[i] * torch.sin(TAU * ((i + 1) * x + phase[i, 0]))
            for i, a in enumerate((0.18, 0.115, 0.08, 0.055))
        )
        return x * 0 + c, d + velocity
    if family == "cells":
        a, b = 0.26 * w[0], 0.13 * w[1]
        r, s = 2 * TAU * x + TAU * phase[1, 0], 2 * TAU * y + TAU * phase[1, 1]
        return (
            c + a * u.sin() * v.cos() + b * r.sin() * s.cos(),
            d - a * u.cos() * v.sin() - b * r.cos() * s.sin(),
        )
    if family == "coupled":
        return (
            c + 0.13 * w[0] * v.cos() + 0.09 * w[1] * (2 * u - v + TAU * phase[1, 0]).sin(),
            d + 0.17 * w[2] * u.sin() + 0.10 * w[3] * (u + 2 * v + TAU * phase[1, 1]).cos(),
        )
    if family == "vortices":
        X, Y = c, d
        for i, (a, b) in enumerate(((0.64, 3.0), (-0.52, 5.0))):
            u = TAU * (x + phase[i, 0])
            v = TAU * (y + phase[i, 1])
            z = a * w[i] * (b * (u.cos() + v.cos() - 2)).exp()
            X, Y = X - z * v.sin(), Y + z * u.sin()
        return X, Y
    raise ValueError(family)


def analytic(z, t, law):
    family, c, d, phase, w = law
    if family != "shear":
        raise ValueError("No known analytic solution")
    j = np.arange(1, 5)
    a = w * np.array([0.18, 0.115, 0.08, 0.055])
    p = TAU * (j[None, :] * (z[:, :1] + 0.5 * c * t[:, None]) + phase[:, 0])
    b = np.sin(p) * np.sinc(c * t[:, None] * j)
    return np.column_stack(((c - 1) * t, t * (d + b @ a)))


def integrate(z, t, law, tol=2e-10):
    initial = np.ascontiguousarray(z.T, dtype=float)
    times = torch.as_tensor(t, dtype=torch.float64)

    def rhs(_, flat):
        x, y = torch.from_numpy(flat.reshape(2, -1))
        dx, dy = field(x, y, law)
        return torch.stack((times * dx, times * dy)).numpy().ravel()

    sol = solve_ivp(
        rhs, (0.0, 1.0), initial.ravel(), method="DOP853", rtol=tol, atol=0.1 * tol, t_eval=[1.0]
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    end = sol.y[:, -1].reshape(2, -1)
    out = (end - initial).T
    out[:, 0] -= t
    return out


def target(z, t, law):
    z, t = z.astype(float), t.astype(float)
    return analytic(z, t, law) if law[0] == "shear" else integrate(z, t, law)


def generate(seed, law, split, size, length=8):
    rng = np.random.default_rng([46017, seed, orbits.SPLITS.index(split)])
    draw = rng.random((size * length, 6))
    h = orbits.spacing("spread", split, draw[:, 2], rng)
    u = np.where(draw[:, 5] < 0.5, h, draw[:, 3])
    x = np.column_stack((draw[:, :2], u, (3 - u) * draw[:, 4], h)).astype(np.float32)
    y = np.zeros((len(x), 4), dtype=np.float32)
    y[:, :2] = orbits.SCALE * target(x[:, :2], x[:, -1], law)
    return torch.from_numpy(x.reshape(size, length, 5)), torch.from_numpy(
        y.reshape(size, length, 4)
    )


class Task(orbits.OrbitTask):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed not in (None, seed):
            raise ValueError("Same system seed required")
        _, family, drift = self.name.split("_")
        law = system(seed, family, drift)
        return {
            k: generate(seed, law, k, train_size if k == "train" else eval_size, self.length)
            for k in orbits.SPLITS
            if k != "train" or train_size
        }


@contextmanager
def installed():
    tasks = {
        n: Task(n, "paths", 5, 4, "short", "rmse")
        for f in FAMILIES
        for d in DRIFTS
        for n in [f"torus_{f}_{d}"]
    }
    with orbits.installed(), patch.dict(TASKS, tasks, clear=True):
        yield
