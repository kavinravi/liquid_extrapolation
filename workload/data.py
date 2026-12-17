"""Unfamiliar schedules on stores with a new port calibration in each episode."""

import numpy as np
import torch

from harness.storage import require
from harness.tasks import Task
from scripts.buffer_bound import words

PORTS = 4
COMMANDS = 12
DIM = PORTS + 5  # port code, setting, header flag, fill flag, readout probe, duration
TASK_NAMES = ("buffer_hard", "buffer_soft", "buffer_valve")
# depth, common tail count, readout uncertainty
PANELS = {
    "short": (0, 7, 0.002),
    "order": (0, 31, 0.0001),
    "far": (0, 127, 0.00001),
    "deep": (3, 31, 0.000001),
}


def system(name, seed):
    require(name in TASK_NAMES, "Unknown buffer law")
    rng = np.random.default_rng([166001, seed])
    coeff = rng.uniform([-0.1, 0.38, -0.18], [0.1, 0.68, 0.18])
    rho = rng.uniform(0.005, 0.02) if name != "buffer_hard" else 0.0
    power = rng.uniform(0.35, 0.72) if name == "buffer_valve" else 1.0
    return coeff, rho, power


def velocity(x, coeff):
    a, b, c = coeff
    p = x[:, :PORTS].astype(float)
    table = (p[..., :PORTS] * p[..., PORTS : PORTS + 1]).sum(1)
    setting = (table[:, None] * x[:, PORTS:, :PORTS]).sum(2)
    return np.exp(a + setting * (b + c * setting))


def simulate(x, params):
    coeff, rho, power = params
    work = velocity(x, coeff) * x[:, PORTS:, -1]
    y = np.zeros((*x.shape[:2], 1), dtype="f")
    h = np.zeros(len(x))
    for i, (z, w) in enumerate(
        zip(x[:, PORTS:, -3].astype(float).T, work.T, strict=True), PORTS
    ):
        if rho:
            base = rho**power
            d = np.abs(z - h) ** power / base
            # The distance raised to power follows a soft version of reflected service.
            end = (base * np.log1p(np.expm1(d) * np.exp(-power * w / base))) ** (
                1 / power
            )
            h = np.where(z == 0, end, 1 - end)
        else:
            h = np.clip(h + (2 * z - 1) * w, 0, 1)
        y[:, i, 0] = h
    return y


def ordinary(rng, n, length, outer=False):
    x = np.zeros((n, PORTS + length, DIM), dtype="f")
    order = rng.random((n, PORTS)).argsort(axis=1)
    p = x[:, :PORTS]
    p[:, :, :PORTS] = np.eye(PORTS)[order]
    p[:, :, PORTS] = (
        rng.uniform(1.2, 1.5, (n, PORTS)) * rng.choice([-1, 1], (n, PORTS))
        if outer
        else rng.uniform(-1, 1, (n, PORTS))
    )
    p[:, :, PORTS + 1] = 1
    v = x[:, PORTS:]
    shape = (n, length)
    v[:, :, :PORTS] = np.eye(PORTS)[rng.integers(PORTS, size=shape)]
    v[:, :, -3] = rng.integers(2, size=shape)
    v[:, :, -1] = rng.uniform(0.05, 0.4, shape)
    return x


def probes(prefix, coeff, spec):
    k, n, eps = spec
    jobs = np.array(list(words(k, n)), dtype=float)
    # All repeated commands are identical down to the stored input bits.
    x = np.repeat(prefix[:, : PORTS + 1], 2, axis=0)
    speed = velocity(x, coeff)
    v = np.repeat(x[:, PORTS:], jobs.shape[1], axis=1)
    orders = np.tile(jobs, (len(prefix), 1))
    amount = (
        np.linspace(0.32, 0.46, len(prefix)).repeat(2)[:, None] * 2 if k == 0 else 1
    )
    v[:, :, -3] = orders > 0
    v[:, :, -1] = np.abs(orders) * amount / speed
    a = np.concatenate((x[:, :PORTS], v), axis=1)
    out = np.tile(a, (3, 1, 1))
    out[len(a) : 2 * len(a), -1, -2] = eps
    out[2 * len(a) :, -1, -2] = -eps
    return out


class Buffer(Task):
    @property
    def length(self):
        return PORTS + COMMANDS

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        params = system(self.name, seed)
        rng = np.random.default_rng([166002, seed if case_seed is None else case_seed])
        x = ordinary(rng, eval_size, COMMANDS)
        bank = dict(id=x)
        bank["long"] = x.copy()
        bank["long"][:, PORTS:, -1] *= 8
        v = np.repeat(x[:, PORTS:], 4, axis=1)
        v[:, :, -1] *= 0.25
        bank["pieces"] = np.concatenate((x[:, :PORTS], v), axis=1)
        bank["history"] = ordinary(rng, eval_size, COMMANDS * 8)
        bank["outer"] = ordinary(rng, eval_size, COMMANDS, True)
        for name, spec in PANELS.items():
            bank[name] = probes(x, params[0], spec)
        if train_size:
            bank["train"] = ordinary(
                np.random.default_rng([166003, seed]), train_size, COMMANDS
            )
        data = {
            k: (torch.from_numpy(v), torch.from_numpy(simulate(v, params)))
            for k, v in bank.items()
        }
        swap = data["id"][0].clone()
        swap[:, :PORTS] = swap[:, :PORTS].roll(1, 0)
        data["swap"] = (swap, data["id"][1])
        return data


def rms(y):
    return float(np.mean(y * y) ** 0.5)


def summarize(raw, targets):
    result = {}
    for name, y in targets.items():
        p = raw[name].astype(float)
        require(not y[:, :PORTS].any() and not p[:, :PORTS].any(), "Nonzero prefix")
        v = y[:, PORTS:, 0].astype(float)
        errors = p[:, PORTS:, 0] - v
        r = result[name] = dict(
            rmse=rms(errors),
            zero=rms(v),
            worst=float(np.abs(errors).max()),
            last=rms(errors[:, -1]),
            mae=float(np.abs(errors).mean()),
        )
        if name == "pieces":
            r["shift"] = rms(p[:, PORTS + 3 :: 4] - raw["id"][:, PORTS:])
        if name in PANELS:
            a, b, c = p[:, -1, 0].reshape(3, -1)
            first, *rest = v[:, -1].reshape(3, -1)
            require(
                np.all(first == rest)
                and (b >= a - 2e-5).all()
                and (c <= a + 2e-5).all()
                and np.allclose(b + c, 2 * a, atol=2e-5, rtol=1e-5),
                "Invalid readout probes",
            )
            low = np.abs(first[::2] - first[1::2]) / 2
            robust = np.maximum(np.abs(b - first), np.abs(c - first))
            gap = a[::2] - a[1::2]
            r.update(
                clean=rms(a - first),
                robust=rms(robust),
                floor=rms(low),
                max_error=float(robust.max()),
                max_floor=float(low.max()),
                min_margin=float((low - robust.reshape(-1, 2).max(1)).min()),
                pair_fraction=float((robust.reshape(-1, 2).max(1) + 1e-5 < low).mean()),
                gap_error=rms(gap - (first[::2] - first[1::2])),
                true_difference=float(np.mean(first[::2] - first[1::2])),
                difference=float(np.mean(gap)),
                sensitivity=float(np.max(b - c) / (2 * PANELS[name][-1])),
            )
    return result
