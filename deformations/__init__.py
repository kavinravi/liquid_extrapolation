"""Paired clocks under a sensor distortion or an amplitude-dependent angular velocity."""

import math
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import torch

from aliasing import BASE, SHIFTS, controls, rotate
from harness import TASKS, Task
from src.tasks import DIMS
from study.models import CLOCK


def law(seed):
    g = torch.Generator().manual_seed(1_410_000_000 + seed)
    r = torch.rand(9, generator=g, dtype=torch.double)
    return {
        "rate": torch.tensor([0.14, 0.3], dtype=torch.double) + 0.12 * r[:2],
        "omega": torch.tensor([0.35, 0.88], dtype=torch.double) + 0.48 * r[2:4],
        "gain": 0.85 + 0.3 * r[4:6],
        "shear": 0.30 + 0.25 * r[6:8],
        "twist": 0.10 + 0.12 * r[8],
    }


def observe(z, shear):
    q, v = z.unbind(-1)
    v = v + shear[0] * torch.tanh(2 * q)
    q = q + shear[1] * torch.sin(1.7 * v)
    return torch.stack((q, v), -1)


def simulate(u, m, d, p, kind, branch):
    rate, omega, center = p["rate"][m], p["omega"][m], u * p["gain"][m]
    decay = torch.exp(-rate * d)
    angle = omega * d + math.tau * branch * (d - d.round())
    twist = p["twist"] * (-torch.expm1(-2 * rate * d)) / (2 * rate)
    history = [u.new_zeros(len(u), 2)]
    for a, b, phi, k in zip(center.T, decay.T, angle.T, twist.T, strict=True):
        if kind == "twist":
            q, v = history[-1].unbind(-1)
            phi = phi + k * ((q - a).square() + v.square())
        history.append(rotate(history[-1], a, b, phi))
    z = torch.stack(history, 1)
    if kind == "sensor":
        z = observe(z, p["shear"])
    elif kind not in ("plain", "twist"):
        raise ValueError(kind)
    x = torch.cat((z[:, :-1], torch.stack((u, m, d * BASE), -1)), -1)
    return x.float(), z[:, 1:].float()


@dataclass(frozen=True)
class Pair(Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        if case_seed is not None:
            raise ValueError("Each seed draws its own dynamics and test examples")
        kind, split = self.name.split("_")
        p = law(seed)
        offset = 1_440_000_000 + 4 * seed
        bank = {}
        for i, (name, count) in enumerate((("train", train_size), ("id", eval_size))):
            if count:
                bank[name] = simulate(*controls(count, offset + i), p, kind, int(split == "high"))
        u, m, d = controls(eval_size, offset + 2)
        for name, span in dict(inside=1.0, **SHIFTS).items():
            for j, branch in enumerate(("low", "high")):
                bank[f"{name}_{branch}"] = simulate(u, m, torch.full_like(d, span), p, kind, j)
        for name, scale, duration in (
            ("drive", 1.6, d),
            ("combined", 1.6, torch.full_like(d, 1.5)),
        ):
            bank[name] = simulate(u * scale, m, duration, p, kind, int(split == "high"))
        return bank


@contextmanager
def installed():
    tasks = {
        f"{kind}_{split}": Pair(f"{kind}_{split}", "core", 5, 2, "half_" + split, "rollout", BASE)
        for kind in ("plain", "sensor", "twist")
        for split in ("low", "high")
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {k: (5, 2) for k in tasks}),
        patch.dict(CLOCK, {k: BASE for k in tasks}),
    ):
        yield
