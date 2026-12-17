"""Short calibration and command programs for an unknown voltage-dependent time constant."""

import numpy as np
import torch

from harness.storage import require
from harness.tasks import Task

PROBES = 8
COMMANDS = 8
LENGTH = PROBES + COMMANDS
TASK_NAMES = ("charge_curve",)
HOLD = 0.14
TIMES = (0, 1, 4, 64)


def profile(rng, n, kind="curve"):
    """Four Bernstein coefficients for C(V), strictly positive on the unit interval."""
    level = rng.uniform(-0.9, 0.3, (n, 1))
    gap = rng.uniform(np.log(1.4), np.log(20), (n, 1))
    z = np.sort(rng.uniform(-0.5, 0.5, (n, 4)), axis=1)
    z[:, 0], z[:, -1] = -0.5, 0.5
    if kind == "flat":
        z[:] = 0
    elif kind == "ridge":
        z[:, 0], z[:, 1], z[:, 2], z[:, 3] = -0.5, 0.5, 0.5, -0.5
    else:
        require(kind == "curve", "Bad device family")
    z *= rng.choice([-1.0, 1.0], size=(n, 1))
    return np.exp(level + gap * z)


def capacitance(h, p):
    q = 1 - h
    a, b, c, d = p.T
    return a * q**3 + 3 * b * q * q * h + 3 * c * h * h * q + d * h**3


def move(y, x, t, p):
    """Invert elapsed time in log distance. All arithmetic here is binary64."""
    a, b, c, d = np.where(x[:, None] == 0, p, p[:, ::-1]).T
    gap = x - y
    r = np.abs(gap)
    b, c, d = (
        3 * (b - a) * r,
        1.5 * (c - 2 * b + a) * r**2,
        (d - 3 * c + 3 * b - a) * r**3 / 3,
    )

    def value(z):
        w = np.exp(-z)
        return a * z + (1 - w) * (b + (1 + w) * (c + d * w) + d), a + w * (
            b + w * (2 * c + 3 * d * w)
        )

    # Bracket each root using positivity of the Bernstein basis.
    lo = t / p.max(axis=1)
    hi = t / p.min(axis=1)
    z = t / (a + b + 2 * c + 3 * d)
    for _ in range(55):
        f, s = value(z)
        err = f - t
        done = np.abs(err) < 5e-14 * (1 + t)
        if done.all():
            return y - gap * np.expm1(-z)
        lo = np.where(err < 0, z, lo)
        hi = np.where(err > 0, z, hi)
        v = z - err / s
        z = np.where(done, z, np.where((v >= lo) & (v <= hi), v, (lo + hi) * 0.5))
    raise ArithmeticError("Step inversion did not converge")


def probes(rng, p):
    n = len(p)
    y = (np.arange(PROBES) + rng.uniform(0.24, 0.76, (n, PROBES))) / PROBES
    y = rng.permuted(y, axis=1).astype("f").astype(float)
    x = (y < 0.5).astype(float)
    t = rng.uniform(0.012, 0.036, y.shape).astype("f").astype(float)
    end = move(y.ravel(), x.ravel(), t.ravel(), p.repeat(PROBES, axis=0)).reshape(n, -1)
    return readings(y, x, t, end)


def readings(y, x, t, end):
    end = end.astype("f").astype(float)
    dist = np.abs(x - end)
    require(np.all((dist > 0) & (dist < np.abs(x - y))), "Unresolved calibration")
    observed = t / np.log(np.abs(x - y) / dist)
    return np.stack([x, y, end, observed, np.ones_like(x), t], axis=2).astype("f")


def queries(y, x, t):
    z = np.zeros_like(x)
    return np.stack(
        [x, np.broadcast_to(y[:, None], x.shape), z, z, z, t], axis=2
    ).astype("f")


def episode(p, cal, v):
    h = v[:, 0, 1].astype(float)
    y = np.zeros((len(v), PROBES + v.shape[1], 1), dtype="f")
    for j, row in enumerate(v.astype(float).transpose(1, 0, 2), PROBES):
        h = move(h, row[:, 0], row[:, -1], p)
        y[:, j, 0] = h
    return torch.from_numpy(np.concatenate([cal, v], axis=1)), torch.from_numpy(y)


def program(rng, n, length):
    return queries(
        rng.random(n),
        rng.integers(2, size=(n, length)),
        rng.uniform(0.05, 0.14, (n, length)),
    )


def pulses(n):
    x = np.repeat([1.0, 0.0], 4 * n)
    t = HOLD * np.tile(np.repeat(TIMES, n), 2)
    return queries(1 - x, x[:, None], t[:, None])


def evaluate(rng, n):
    p = profile(rng, n)
    support = probes(rng, p)
    v = program(rng, n, COMMANDS)
    data = {"id": episode(p, support, v)}
    for name, factor in (("double", 2), ("long", 8)):
        w = v.copy()
        w[:, :, -1] *= factor
        data[name] = episode(p, support, w)
    data["history"] = episode(p, support, program(rng, n, 4 * COMMANDS))
    data["swap"] = (data["long"][0].clone(), data["long"][1])
    data["swap"][0][:, :PROBES] = torch.from_numpy(np.roll(support, 1, axis=0))
    data["pulse"] = episode(np.tile(p, (8, 1)), np.tile(support, (8, 1, 1)), pulses(n))
    for name in ("ridge", "flat"):
        q = profile(rng, n, name)
        data[name] = episode(q, probes(rng, q), w)
    return data


class Charge(Task):
    @property
    def length(self):
        return LENGTH

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        rng = np.random.default_rng([165001, seed if case_seed is None else case_seed])
        result = evaluate(rng, eval_size)
        if train_size:
            r = np.random.default_rng([165002, seed])
            p = profile(r, train_size)
            result["train"] = episode(p, probes(r, p), program(r, train_size, COMMANDS))
        return result


def rms(y):
    return float(np.mean(y * y) ** 0.5)


def summarize(raw, targets):
    result = {}
    for name, y in targets.items():
        p = raw[name].astype(float)
        require(not y[:, :PROBES].any() and not p[:, :PROBES].any(), "Nonzero prefix")
        e = (p - y)[:, PROBES:, 0]
        z = y[:, PROBES:, 0]
        r = result[name] = dict(
            rmse=rms(e),
            zero=rms(z),
            worst=float(np.abs(e).max()),
            last=rms(e[:, -1]),
            mae=float(np.mean(np.abs(e))),
        )
        if name == "pulse":
            group = e.reshape(2, len(TIMES), -1)
            for kind, v in zip(("up", "down"), group, strict=True):
                r[kind] = float(np.max(np.abs(v), axis=0).mean())
    return result
