"""Tracer flux with a hidden actuator and a state-dependent transport time."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from delay import delayed, signs
from extension import paths
from extension.flow import PathModel
from harness import TASKS, Task
from latent import summarize

LAWS = ("linear", "abs", "cubic")
ACTUATORS = (*LAWS, "adaptive", "end")


def reference(commands, law, rate=2.0, amplitude=0.6, strength=3.0):
    """Binary64 mean speed. The simulator also accepts fitted actuator parameters."""
    u, _, t = commands.astype(np.float64, copy=False).transpose(2, 1, 0)
    z = np.zeros(u.shape[1])
    speed = np.empty_like(u)
    for i, (a, h) in enumerate(zip(u, t, strict=True)):
        decay = rate * np.exp(strength * a**2) if law == "adaptive" else rate
        e = z - a
        f = np.exp(-h * decay)
        if law in ("linear", "adaptive"):
            z = a + f * e
            area = e * (1 - f) / decay
        elif law == "abs":
            b = strength * np.abs(e) * (1 - f)
            z = a + f * e / (1 + b)
            area = np.sign(e) * np.log1p(b) / (decay * strength)
        elif law in ("cubic", "end"):
            r = np.sqrt(strength)
            final = f * e / np.sqrt(1 + strength * e**2 * (1 - f**2))
            z = a + final
            area = (np.arctan(r * e) - np.arctan(r * final)) / (r * decay)
        else:
            raise ValueError(law)
        speed[i] = 1 + amplitude * (z if law == "end" else a + area / h)
    return speed.T


def flux(commands, speed):
    """Integrate the tracer by its jumps, then difference the delivered mass."""
    x, dt = commands[:, :, 1:].astype(np.float64, copy=False).transpose(2, 0, 1)
    if (
        not np.isfinite(speed).all()
        or (speed <= 0).any()
        or (dt <= 0).any()
        or speed.shape != dt.shape
    ):
        raise ValueError("Invalid clock")
    end = (speed * dt).cumsum(1)
    jumps = np.diff(x, axis=1, prepend=0)
    # Keep the temporary array small on the full training bank.
    mass = np.empty_like(end)
    for start in range(0, len(end), 512):
        s = slice(start, start + 512)
        begin = np.pad(end[s, :-1], ((0, 0), (1, 0)))
        distance = np.maximum(end[s, :, None] - 1 - begin[:, None, :], 0)
        mass[s] = np.einsum("ijk,ik->ij", distance, jumps[s])
    return np.diff(mass, axis=1, prepend=0) / dt


def commands(rng, n, length):
    shape = n, length
    return np.stack(
        (rng.uniform(-1, 1, shape), signs(rng, *shape), rng.integers(12, 21, shape) / 128), -1
    ).astype(np.float32)


class VolumeTask(Task):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        law = self.name.removeprefix("volume_")
        rng = np.random.default_rng([1_863_000_001, seed if case_seed is None else case_seed])
        data = {}
        if train_size:
            data["train"] = commands(np.random.default_rng([1_863_000_000, seed]), train_size, 24)
        x = data["id"] = commands(rng, eval_size, 24)
        for k, part in ((2, "twice"), (4, "four")):
            z = data[part] = commands(rng, eval_size, 24 * k)
            z[..., 2] = x[..., 2].repeat(k, 1) / k
        data["held"] = x.repeat(4, 1)
        data["held"][..., 2] /= 4
        data["slow"] = x.copy()
        data["slow"][..., 2] *= 2
        data["persistent"] = x.copy()
        data["persistent"][..., 0] = signs(rng, eval_size, 4).repeat(6, 1)
        data["long"] = np.concatenate((x, commands(rng, eval_size, 72)), axis=1)
        return {
            part: (
                torch.from_numpy(z),
                torch.from_numpy(flux(z, reference(z, law))).float().unsqueeze(2),
            )
            for part, z in data.items()
        }


@contextmanager
def installed():
    worlds = {
        f"volume_{k}": VolumeTask(f"volume_{k}", "paths", 3, 1, "four", "rmse", 0.125) for k in LAWS
    }
    with (
        patch.dict(TASKS, worlds, clear=True),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield


def actuator(u, t, kind, rate, amplitude, strength):
    """Differentiable exact held-drive evolution. Only the 'end' quadrature is approximate."""
    decay = rate * torch.exp(strength * u.square()) if kind == "adaptive" else rate
    scale = t * decay
    f = (-scale).exp()
    change = -torch.expm1(-scale)
    if kind in ("linear", "adaptive"):
        p, w = f, change / scale
    elif kind == "cubic" or kind == "end":
        b = -strength * torch.expm1(-2 * scale)
        r = strength.sqrt()
    elif kind != "abs":
        raise ValueError(kind)
    z = torch.zeros_like(u[:, 0])
    values = []
    for i, drive in enumerate(u.unbind(1)):
        e = z - drive
        if kind in ("linear", "adaptive"):
            final = e * p[:, i]
            mean = e * w[:, i]
        elif kind == "abs":
            b = strength * e.abs() * change[:, i]
            final = f[:, i] * e / (1 + b)
            # The analytic derivative at zero is nonzero.
            ratio = torch.where(b == 0, 1.0, torch.log1p(b) / b.clamp_min(1e-30))
            mean = e * change[:, i] * ratio / scale[:, i]
        else:
            final = f[:, i] * e * torch.rsqrt(1 + b[:, i] * e.square())
            if kind == "end":
                mean = final
            else:
                angle = torch.atan(r * (e - final) / (1 + strength * e * final))
                mean = angle / (scale[:, i] * r)
        z = drive + final
        values.append(drive + mean)
    return 1 + amplitude * torch.stack(values, dim=1)


class Clock(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        if kind in ACTUATORS:
            self.log_rate = nn.Parameter(torch.empty(()).uniform_(0.0, 1.25))
            self.gain = nn.Parameter(torch.empty(()).uniform_(-0.45, 1.1))
            if kind != "linear":
                self.extra = nn.Parameter(
                    torch.zeros(()) if kind == "adaptive" else torch.empty(()).uniform_(-0.35, 0.8)
                )
        else:
            if kind == "local":
                self.net = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, 1))
                head = self.net[-1]
            else:
                self.net = PathModel(kind, width, features=2)
                head = self.net.head[-1]
            with torch.no_grad():
                head.weight.mul_(0.02)
                head.bias.mul_(0.02)

    def coefficients(self):
        strength = self.log_rate.new_zeros(())
        if self.kind != "linear":
            strength = self.extra if self.kind == "adaptive" else self.extra.double().exp()
        return self.log_rate.double().exp(), 0.9 * self.gain.double().sigmoid(), strength.double()

    def speed(self, x):
        u, _, dt = x.unbind(-1)
        if self.kind in ACTUATORS:
            return actuator(u.double(), dt.double(), self.kind, *self.coefficients())
        y = self.net(torch.stack((u, dt), -1)).squeeze(-1)
        return 1 + 0.8 * torch.tanh(y.double())

    def forward(self, x):
        u, tracer, dt = x.double().unbind(-1)
        speed = self.speed(x)
        past = delayed(torch.stack((tracer, u, speed * dt), -1), 1.0)
        return (speed * past).to(x.dtype).unsqueeze(-1)


def model(task, width, *, kind, clock):
    if not isinstance(task, VolumeTask):
        raise ValueError("Expected a volume task")
    return Clock(kind, width) if clock else PathModel(kind, width)
