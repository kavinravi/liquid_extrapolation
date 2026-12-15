"""Noise-free synthetic tasks for the development protocol. All sampling is on CPU."""

import torch
from torch.nn.functional import one_hot

LENGTH = 24
DIMS = {"register": (11, 2), "pendulum": (5, 2), "switching": (4, 1)}
CONDITIONS = {
    "register": ("id", "gap1", "gap2"),
    "pendulum": ("id", "k1", "k2", "long"),
    "switching": ("id", "dt1", "dt2", "dwell1", "dwell2", "long"),
}


def pendulum_field(state, torque, stiffness):
    q, v = state.unbind(-1)
    return torch.stack((v, torque - 0.15 * v - stiffness * q.sin()), -1)


def pendulum_step(state, torque, stiffness, dt=0.1, substeps=4):
    h = dt / substeps
    for _ in range(substeps):
        k1 = pendulum_field(state, torque, stiffness)
        k2 = pendulum_field(state + h * k1 / 2, torque, stiffness)
        k3 = pendulum_field(state + h * k2 / 2, torque, stiffness)
        k4 = pendulum_field(state + h * k3, torque, stiffness)
        state = state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return state


def switching_step(y, z, drive, mode, dt):
    rate = 0.5 + 3.5 * mode
    a, b = (-rate * dt).exp(), (-2 * dt).exp()
    y_next = drive + (y - drive) * b + 2 * (z - drive) * (a - b) / (2 - rate)
    return y_next, drive + (z - drive) * a


def generate(task, split, n, seed):
    """Return [batch, time, features] and post-step targets. The last feature is dt."""
    stream = ("train", *CONDITIONS[task]).index(split)
    g = torch.Generator().manual_seed(100 * seed + 10 * list(DIMS).index(task) + stream)
    t = {"gap1": 36, "gap2": 48, "long": 96}.get(split, LENGTH)

    def uniform(low, high, *shape):
        return torch.empty(shape, dtype=torch.float64).uniform_(low, high, generator=g)

    if task == "register":
        events = torch.randint(10, (n, t), generator=g)
        events[:, 0] %= 2
        events[:, LENGTH:] = torch.randint(2, 10, (n, t - LENGTH), generator=g)
        last_write = ((events < 2) * torch.arange(t)).cummax(dim=1).values
        x = torch.cat((one_hot(events, 10).float(), torch.ones(n, t, 1)), -1)
        return x, events.gather(1, last_write)

    drive = uniform(-1, 1, n, t)
    if task == "pendulum":
        limits = {"k1": (1.5, 1.75), "k2": (2.0, 2.25)}.get(split, (0.75, 1.25))
        k = uniform(*limits, n)
        states = [torch.stack((uniform(-1, 1, n), uniform(-0.7, 0.7, n)), -1)]
        for u in drive.unbind(1):
            states.append(pendulum_step(states[-1], u, k))
        controls = torch.stack(
            (drive, k[:, None].expand_as(drive), torch.full_like(drive, 0.1)), -1
        )
        path = torch.stack(states, 1)
    else:
        limits = {"dt1": (0.4, 0.5), "dt2": (0.55, 0.65)}.get(split, (0.15, 0.35))
        dt = uniform(*limits, n, t)
        lo, hi = {"dwell1": (5, 6), "dwell2": (7, 8)}.get(split, (2, 4))
        ends = torch.randint(lo, hi + 1, (n, t), generator=g).cumsum(1)
        segments = torch.searchsorted(ends, torch.arange(t).repeat(n, 1), right=True)
        mode = (segments + torch.randint(2, (n, 1), generator=g)) % 2
        controls = torch.stack((drive, mode, dt), -1)
        y = z = torch.zeros(n, dtype=torch.float64)
        observed = [y]
        for control in controls.unbind(1):
            y, z = switching_step(y, z, *control.unbind(1))
            observed.append(y)
        path = torch.stack(observed, 1).unsqueeze(-1)

    x = torch.cat((path[:, :-1], controls), -1)
    return x.float(), path[:, 1:].float()
