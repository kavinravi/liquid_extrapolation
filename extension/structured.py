"""Isolate zero-time readout jumps, constant-command evidence and modal dynamics."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import paths
from .flow import STEP, PathModel, event_bias


def polar_step(h, center, r, w, b, g, t):
    """Closed form with angular speed w+g |h-c|² and decay r+b |h-c|², r,b>0."""
    x, y = (h - center).chunk(2, -1)
    power = x.square() + y.square()
    log_factor = torch.log1p(b * power * (-torch.expm1(-2 * r * t)) / r)
    scale = (-r * t - 0.5 * log_factor).exp()
    angle = w * t + g * log_factor / (2 * b)
    co, si = angle.cos(), angle.sin()
    return center + torch.cat((scale * (co * x - si * y), scale * (si * x + co * y)), -1)


def damped_step(h, center, r, w, t):
    """Exact position-velocity update for independent underdamped modes."""
    q, v = h.chunk(2, -1)
    z = q - center
    co = (w * t).cos()
    si = (w * t).sin() / w
    scale = (-r * t).exp()
    q1 = center + scale * (z * co + (v + r * z) * si)
    v1 = scale * (v * co - ((r.square() + w.square()) * z + r * v) * si)
    return torch.cat((q1, v1), -1)


class Modes(nn.Module):
    def __init__(self, d, kind):
        super().__init__()
        self.kind = kind
        assert kind in ("polar", "damped")
        hidden, outputs = (3 * d // 2, 3 * d) if kind == "polar" else (round(2.4 * d), 3 * d // 2)
        self.coefficients = nn.Sequential(
            nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, outputs)
        )

    def forward(self, x, dt):
        d = x.shape[-1]
        raw = self.coefficients(x)
        if self.kind == "polar":
            c, r, w, b, g = raw.split((d, d // 2, d // 2, d // 2, d // 2), -1)
            params = (
                c.tanh(),
                F.softplus(r) + 1e-4,
                2 * w.tanh(),
                F.softplus(b) + 1e-4,
                g.tanh(),
                dt,
            )
            step = polar_step
        else:
            c, r, w = raw.chunk(3, -1)
            params = (c.tanh(), F.softplus(r) + 1e-4, 2 * w.sigmoid() + 1e-4, dt)
            step = damped_step
        h = torch.zeros_like(x[:, 0])
        history = []
        for args in zip(*(p.unbind(1) for p in params), strict=True):
            h = step(h, *args)
            history.append(h)
        return torch.stack(history, 1)


class StateReadout(PathModel):
    """The residual context sets coefficients but cannot directly enter the observation."""

    def __init__(self, arm, d):
        readout, kind = arm.split("_", 1)
        if readout not in ("norm", "linear", "local"):
            raise ValueError(arm)
        view = "point" if readout == "local" else "event"
        modal = kind in ("polar", "damped")
        super().__init__(view + "_" + ("spiral" if modal else kind), d)
        if modal:
            self.kind = kind
            self.cell = Modes(d, kind)
        if readout in ("linear", "local"):
            self.head = self.head[1]
            self.head.bias = None

    def forward(self, x):
        control = x[..., :-1]
        dt = x[..., -1:]
        z = self.embed(control)
        if self.view == "point":
            z = z + self.first(z)
        else:
            bias = event_bias(control, self.slopes)
            z = self.first(z, dt, bias)
            b, t, d = z.shape
            q, k, v = (
                self.qkv(self.attn_norm(z))
                .view(b, t, 3, 4, d // 4)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            z = z + self.proj(att.transpose(1, 2).reshape(b, t, d))
        return self.head(self.cell(self.norm(z), dt / STEP))


def model(arm, cfg):
    if arm.startswith(("event_", "token_")):
        return PathModel(arm, cfg["width"])
    return StateReadout(arm, cfg["width"])


SYSTEMS = (*paths.SYSTEMS, "duffing")


def duffing(x, substeps=16):
    y = v = x.new_zeros(len(x))
    traj = []
    for event in x.unbind(1):
        u, m, t = event.unbind(-1)
        k = 2 + 3 * m
        dt = t / substeps

        def force(q, speed):
            return k * (u - q) - 0.42 * speed - 2.5 * q**3

        for _ in range(substeps):
            a = force(y, v)
            vy = v + dt * a / 2
            b = force(y + dt * v / 2, vy)
            vz = v + dt * b / 2
            c = force(y + dt * vy / 2, vz)
            vw = v + dt * c
            d = force(y + dt * vz, vw)
            y = y + dt / 6 * (v + 2 * vy + 2 * vz + vw)
            v = v + dt / 6 * (a + 2 * b + 2 * c + d)
        traj.append(y)
    return torch.stack(traj, 1).unsqueeze(-1)


def simulate(task, x):
    return duffing(x) if task == "duffing" else paths.observe(task, x)


def datasets(task, seed, train_size, eval_size):
    repeated = task.startswith("hold_")
    system = task.removeprefix("hold_")
    offset = 52_000_000 + seed * 100 + SYSTEMS.index(system) * 10
    x = paths.controls(train_size, 24, 1, offset)
    if repeated:
        # Identical time draws. Even rows hold a command over three ordinary intervals.
        x[::2, :, :2] = x[::2, ::3, :2].repeat_interleave(3, 1)
    out = {"train": (x.float(), simulate(system, x).float())}
    for i, (name, length, factor, folds) in enumerate(paths.GRIDS, 1):
        x = paths.controls(eval_size, length, factor, offset + i)
        fine = paths.subdivide(x, folds)
        y = simulate(system, fine)
        out[name] = (x.float(), y[:, folds - 1 :: folds].contiguous().float())
        out[name + "_fine"] = (fine.float(), y.float())
    prefix, y0 = out["id"]
    command = paths.controls(eval_size, 1, 1, offset + 5).float()
    command[..., 2] = 0
    out["zero"] = (torch.cat((prefix, command), 1), torch.cat((y0, y0[:, -1:]), 1))
    short = paths.controls(eval_size, 24, 0.01, offset + 6)
    out["short"] = (short.float(), simulate(system, short).float())
    # Same physical target, but the reported subinterval controls carry small measurement jitter.
    fine, y = out["x8_fine"]
    noise = torch.randn(fine.shape[:2], generator=torch.Generator().manual_seed(offset + 7))
    jitter = fine.clone()
    jitter[..., 0] += noise * 1e-4
    out["jitter"] = (jitter, y)
    return out


def summarize(predictions, targets):
    result = paths.summarize(predictions, targets)
    p = predictions["zero"].astype(np.float64)
    out = predictions["short"].astype(np.float64)
    a = predictions["jitter"][:, 7::8].astype(np.float64)
    result["zero"] = dict(
        jump=np.sqrt(((p[:, -1] - p[:, -2]) ** 2).mean()),
        error=np.sqrt(((p[:, -1] - targets["zero"][:, -1]) ** 2).mean()),
    )
    result["short"] = dict(rmse=np.sqrt(((out - targets["short"]) ** 2).mean()))
    result["jitter"] = dict(
        rmse=np.sqrt(((a - targets["x8"]) ** 2).mean()),
        change=np.sqrt(((a - predictions["x8_fine"][:, 7::8]) ** 2).mean()),
    )
    return result
