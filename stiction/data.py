"""Training inputs and independent checks for persistent motion after a reversal."""

import numpy as np
import torch

from harness.storage import require
from harness.tasks import Task

LENGTH = 12
LAWS = ("slide", "drag", "delayed", "drift", "linear")
TASK_NAMES = tuple("stick_" + n for n in LAWS)
PAIRED = {"two": 2.0, "rest": 16.0, "far": 128.0}


def system(seed):
    """One unknown device per draw. All five conditions share its coefficients."""
    rng = np.random.default_rng([158001, seed])
    w = rng.uniform(0.5, 1.5, 6)
    return (
        w / w.sum(),
        rng.uniform(0.12, 0.4, 6),
        rng.uniform(2.5, 7, 6),
        rng.uniform(4, 12, 6),
        rng.uniform(0.1, 0.4, 6),
    )


def advance(law, q, y, u, m, dt, parameters):
    """Hold the level and speed setting constant. Coordinate arrays end in channels."""
    _, gap, rate, pole, bend = parameters
    center = u + bend * (np.tanh(2 * u) / np.tanh(2) - u)
    a = rate * (0.8 + 0.4 * m)
    distance = np.abs(q - center)
    excess = np.maximum(0, distance - gap)
    sign = np.sign(q - center)
    if law == "linear":
        level = center + (q - center) * np.exp(-a * dt)
    elif law == "drag":
        # Quadratic drag on the moving part gives an algebraic tail.
        level = q - sign * excess * (1 - 1 / (1 + 3 * a * excess * dt))
    elif law == "drift":
        # Slow creep inside the strip is a negative control for exact storage.
        creep = 0.12
        t = np.log1p(excess / (creep * gap)) / a
        start = np.minimum(distance, gap)
        outside = (1 - creep) * gap + (excess + creep * gap) * np.exp(-a * dt)
        inside = start * np.exp(-a * creep * np.maximum(0, dt - t))
        level = center + sign * np.where(dt < t, outside, inside)
    else:
        require(law in ("slide", "delayed"), "Unknown simulated law")
        target = q - sign * excess
        level = target + (q - target) * np.exp(-a * dt)
        if law == "delayed":
            # Exponential convolution without an overflow near coincident poles.
            delta = np.abs(a - pole) * dt
            ratio = np.where(
                delta == 0, 1, -np.expm1(-delta) / np.where(delta == 0, 1, delta)
            )
            cross = pole * dt * np.exp(-np.minimum(a, pole) * dt) * ratio
            y = target + (y - target) * np.exp(-pole * dt) + (q - target) * cross
            return level, y
    return level, level


def simulate(law, x, parameters):
    q = y = 0
    result = []
    for row in np.moveaxis(x.astype(float), 1, 0):
        q, y = advance(law, q, y, *np.split(row, 3, axis=1), parameters)
        result.append(y @ parameters[0])
    return np.stack(result, 1)[..., None]


def path(rng, n):
    x = np.empty((n, LENGTH, 3), dtype=np.float32)
    x[..., 0] = rng.uniform(-1, 1, (n, LENGTH))
    x[..., 1] = rng.integers(2, size=(n, LENGTH))
    x[..., 2] = rng.uniform(0.1, 0.25, (n, LENGTH))
    return x


def quartet(rng, n):
    """Both histories end at the same input. Only their preceding levels differ."""
    a = path(rng, n)
    a[:, -1, 0] = rng.uniform(-0.32, 0.32, n)
    b = a.copy()
    delta = rng.uniform(0.46, 0.66, (n, 2))
    for x, sign in ((a, 1), (b, -1)):
        x[:, -3:-1, 0] = x[:, -1, :1] + sign * delta
    return np.stack([a, b])


class Stick(Task):
    @property
    def length(self):
        return LENGTH

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        law = self.name.removeprefix("stick_")
        parameters = system(seed)
        rng = np.random.default_rng([158002, seed if case_seed is None else case_seed])
        a = path(rng, eval_size)
        bank = dict(id=a)
        for name, k in (("twice", 2), ("eight", 8)):
            x = a.copy()
            x[..., 2] *= k
            bank[name] = x
        q = quartet(rng, eval_size)
        for name, t in PAIRED.items():
            late = q.copy()
            late[:, :, -1, 2] = t
            bank[name] = np.concatenate([q, late]).reshape(-1, LENGTH, 3)
        if train_size:
            bank["train"] = path(np.random.default_rng([158003, seed]), train_size)
        return {
            k: (
                torch.from_numpy(x),
                torch.from_numpy(simulate(law, x, parameters).astype("f")),
            )
            for k, x in bank.items()
        }


def rms(x):
    return float(np.mean(x**2) ** 0.5)


def summarize(raw, targets):
    result = {}
    for key, target in targets.items():
        y = target.astype(float)
        err = raw[key].astype(float) - y
        r = result[key] = dict(rmse=rms(err), zero=rms(y), terminal=rms(err[:, -1]))
        if key not in PAIRED:
            continue
        a, b, c, d = y[:, -1, 0].reshape(4, -1)
        pred = raw[key][:, -1, 0].astype(float).reshape(4, -1)
        early = pred[:2] - np.stack([a, b])
        late = pred[2:] - np.stack([c, d])
        # Lower bounds give the comparator the true answers on unconstrained rows.
        r.update(
            early=rms(early),
            late=rms(late),
            memory_floor=rms(c - d) / np.sqrt(8),
            time_floor=0.5 * rms(np.stack([c - a, d - b])),
            additive_floor=0.25 * rms((c - d) - (a - b)),
            contrast=0.5 * rms(late[0] - late[1]),
            bias=0.5 * rms(late[0] + late[1]),
        )
        for k in ("memory_floor", "time_floor", "additive_floor"):
            r[k] = float(r[k])
    return result
