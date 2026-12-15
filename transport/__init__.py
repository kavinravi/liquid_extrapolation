"""Infer held-command maps by composing two learned intervals and their inverses."""

import torch
from torch import nn


def powers(ticks):
    """Shortest signed solution of 31*a + 33*b = ticks, for nonnegative integer ticks."""
    if type(ticks) is not int or ticks < 0:
        raise ValueError("Expected a nonnegative tick count")
    a = (pow(31, -1, 33) * ticks) % 33
    b = (ticks - 31 * a) // 33
    return min(((a, b), (a - 33, b + 31)), key=lambda p: abs(p[0]) + abs(p[1]))


def schedule(ticks):
    """Use a backward step as soon as it cannot take the elapsed time below zero."""
    a, b = powers(ticks)
    if a >= 0 and b >= 0:
        return [31] * a + [33] * b
    step, back, count = (31, 33, -b) if b < 0 else (33, 31, -a)
    clock = 0
    seq = []
    for _ in range(abs(a) + abs(b)):
        if count and clock >= back:
            seq.append(-back)
            clock -= back
            count -= 1
        else:
            seq.append(step)
            clock += step
    if clock != ticks or count:
        raise ArithmeticError("Invalid duration composition")
    return seq


def compose(w, ticks, order="balanced"):
    a, b = powers(ticks)
    if order not in ("balanced", "forward", "inverse"):
        raise ValueError(order)
    if order == "balanced" and min(a, b) < 0:
        matrices = {31: w[0], 33: w[1]}
        back = 31 if a < 0 else 33
        matrices[-back] = torch.linalg.inv(matrices[back])
        first, *rest = schedule(ticks)
        value = matrices[first]
        for t in rest:
            value = matrices[t] @ value
        return value
    low, high = (torch.linalg.matrix_power(x, p) for x, p in zip(w, (a, b), strict=True))
    return low @ high if (a < 0) != (order == "inverse") else high @ low


class Transport(nn.Module):
    def __init__(self, task, width, *, nonlinear=False):
        super().__init__()
        if task.observed != 2 or task.input_dim != 5:
            raise ValueError("Expected two state coordinates, a drive, a binary mode and time")
        self.clock = task.dt_scale
        self.raw = nn.Parameter(torch.zeros(2, 2, 2, 4))
        self.register_buffer("eye", torch.eye(4).expand(2, 2, 4, 4).clone())
        if nonlinear:

            def shear():
                return nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, 1))

            self.f, self.g = shear(), shear()

    def coordinates(self, state, command, invert=False):
        if not hasattr(self, "f"):
            return state
        x, y = state.split(1, -1)
        if invert:
            y = y - self.g(torch.cat((x, command), -1))
            x = x - self.f(torch.cat((y, command), -1))
        else:
            x = x + self.f(torch.cat((y, command), -1))
            y = y + self.g(torch.cat((x, command), -1))
        return torch.cat((x, y), -1)

    def matrices(self):
        top = self.eye[..., :2, :] + 6 * self.raw
        return torch.cat((top, self.eye[..., 2:, :]), -2)

    def forward(self, x):
        state, u, m, dt = x.split((2, 1, 1, 1), -1)
        k = dt.squeeze(-1) * (32 / self.clock)
        if not ((k >= 0) & (k == k.round()) & torch.isfinite(k)).all():
            raise ValueError("Duration must lie on the 1/32 grid")
        mode = m.squeeze(-1).long()
        if not ((m == 0) | (m == 1)).all():
            raise ValueError("Expected a binary mode")
        w = self.matrices()
        if ((k == 31) | (k == 33)).all():
            mat = w[(k == 33).long(), mode, :2]
        else:
            times, idx = k.long().unique(return_inverse=True)
            maps = torch.stack([compose(w.double(), t) for t in times.tolist()]).to(x.dtype)
            mat = maps[idx, mode, :2]
        command = x[..., 2:4]
        h = self.coordinates(state, command)
        augmented = torch.cat((h, u, torch.ones_like(u)), -1)
        result = (mat * augmented.unsqueeze(-2)).sum(-1)
        return self.coordinates(result, command, invert=True)
