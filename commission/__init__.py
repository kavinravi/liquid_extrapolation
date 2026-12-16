"""Forecast from one commissioning record, then order three commands on a new device."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

import contexts
from chains import hold
from contexts import COUNT, KINDS, META, NOISE
from extension import paths
from harness import TASKS
from scheduling import ORDERS
from src.tasks import DIMS
from study.models import CLOCK

LAWS = (*KINDS, "chain", "delay", "difference")
GRIDS = ("short", "longer", "extreme", "equal", "uneven")
GOALS = np.arange(-2, 3) / 8


def mixed(seed, n, train):
    """One training population. No family label appears in a token."""
    if n < 2 or n % 2:
        raise ValueError("Expected whole pairs")
    rng = np.random.default_rng([121903, seed])
    size = 2 * ((n + 7) // 8) if train else n
    blocks = [
        contexts.episodes(kind, int(rng.integers(2**32)), size, train) for kind in KINDS
    ]
    if not train:
        return tuple(
            torch.cat(part) for part in zip(*(b["id"] for b in blocks), strict=True)
        )
    order = rng.permutation(n)
    return tuple(
        torch.stack(part, 1).flatten(0, 1)[:n][order]
        for part in zip(*blocks, strict=True)
    )


def simulate(law, u, m, dt, params):
    a, b, orientation, aa, bb, flip = params
    if law in KINDS:
        return contexts.response(law, u, m, dt, a, b, orientation)
    if law == "difference":
        return 0.5 * (
            contexts.response("valve", u, m, dt, a, b, orientation)
            - contexts.response("lag", u, m, dt, aa, bb, flip)
        )
    mode = np.abs(m - orientation[:, None])
    if law == "delay":
        # Integrate each command only up to the transport-delayed observation time.
        end = dt.cumsum(1)
        read = end - (0.12 + (b[:, None] - 1.1) / 12)
        rate = a[:, None] * (0.35 + 1.3 * mode)
        state = np.zeros_like(end)
        for drive, speed, t0, width in zip(
            u.T, rate.T, (end - dt).T, dt.T, strict=True
        ):
            duration = np.clip(read - t0[:, None], 0, width[:, None])
            state -= np.expm1(-speed[:, None] * duration) * (drive[:, None] - state)
        return state
    if law != "chain":
        raise ValueError(law)
    rate = (a[:, None] + 1) * (0.65 + 0.7 * mode)
    state = np.zeros((3, len(u)))
    out = []
    for command, t, k in zip(u.T, dt.T, rate.T, strict=True):
        state = hold(state, command, t, k)
        out.append(state[2])
    return np.stack(out, 1)


def orders(seed, n):
    if n < 2 or n % 2:
        raise ValueError("Expected whole pairs")
    rng = np.random.default_rng([121904, seed])
    p = n // 2

    def twins(x):
        return x.repeat(2, 0)

    def parameters():
        orientation = twins(rng.integers(0, 2, p))
        orientation[1::2] = 1 - orientation[1::2]
        return (
            twins(rng.uniform(1.3, 3.2, p)),
            twins(rng.uniform(1.1, 2.9, p)),
            orientation,
        )

    params = parameters() + parameters()
    repeated = tuple(v.repeat(6) for v in params)
    cal_u = twins(rng.uniform(-1, 1, (p, COUNT))).astype("f").astype(float)
    cal_m = twins(rng.integers(0, 2, (p, COUNT)))
    cal_t = twins(rng.uniform(0.175, 0.325, (p, COUNT))).astype("f").astype(float)
    noise, other = (twins(rng.normal(0, NOISE, (p, COUNT))) for _ in range(2))
    histories = []
    for law in LAWS:
        y = simulate(law, cal_u, cal_m, cal_t, params)
        y += (noise - other) / 2 if law == "difference" else noise
        histories.append(
            np.stack((cal_u, cal_m, y, cal_t), -1).reshape(n, META).repeat(6, 0)
        )

    drives = (
        (twins(rng.uniform(0.55, 1.0, (p, 1, 1))) * ORDERS)
        .reshape(-1, 3)
        .astype("f")
        .astype(float)
    )
    modes = np.abs(twins(rng.integers(0, 2, (p, 1))) - [0, 1, 0]).repeat(6, 0)
    q = twins(rng.random((p, 1))).repeat(6, 0).repeat(3, 1)
    part = twins(rng.choice([0.125, 0.875], size=(p, 3))).repeat(6, 0)

    def pack(t, folds=1):
        u = drives.repeat(folds, 1)
        m = modes.repeat(folds, 1)
        t = t.astype("f").astype(float)
        targets = [simulate(law, u, m, t, repeated) for law in LAWS]
        x = np.zeros((len(LAWS), len(u), u.shape[1], META + 3), dtype="f")
        x[:, :, 0, :META] = histories
        x[..., META:] = np.stack((u, m, t), -1)
        return torch.from_numpy(x.reshape(-1, *x.shape[2:])), torch.from_numpy(
            np.concatenate(targets)[..., None].astype("f")
        )

    dt = np.round((0.56 + 0.08 * q) * 2**20) / 2**20
    data = dict(short=pack(0.175 + 0.15 * q), longer=pack(dt), extreme=pack(2 * dt))
    for name, first in (("equal", dt / 2), ("uneven", dt * part)):
        x, y = pack(np.stack((first, dt - first), -1).reshape(-1, 6), 2)
        torch.testing.assert_close(y[:, 1::2], data["longer"][1], atol=4e-7, rtol=2e-6)
        # Anchor all three decisions to identical stored targets, including ties.
        y[:, 1::2] = data["longer"][1]
        data[name] = x, y
    return data


def decision(raw, truth):
    """Rows are ordered by pair, orientation and action. Goal is identical within pair."""
    if (
        raw.shape != truth.shape
        or raw.ndim != 3
        or raw.shape[1:] != (3, 1)
        or len(raw) % 12
        or not len(raw)
    ):
        raise ValueError("Expected six orders for each of two devices")
    p, y = [x.astype(float).reshape(-1, 2, 6, 3) for x in (raw, truth)]
    if not (np.isfinite(p).all() and np.isfinite(y).all()):
        raise ValueError("Invalid predictions or targets")

    def rms(x):
        return float(np.sqrt(np.mean(x**2)))

    forecast, final = p[..., -1], y[..., -1]
    cost = np.abs(final[:, :, None, :] - GOALS[:, None])
    optimal = cost.min(-1, keepdims=True)
    span = np.ptp(final, axis=-1, keepdims=True)[..., None]
    loss = (cost - optimal) / np.where(span > 0, span, 1)
    choices = np.abs(forecast[:, :, None, :] - GOALS[:, None]).argmin(-1, keepdims=True)
    regret = np.take_along_axis(loss, choices, -1)
    swapped = np.take_along_axis(loss, choices[:, ::-1], -1)

    def blind(c):
        return float(c.mean(1).min(-1).mean())

    def centered(x):
        return x - x.mean(-1, keepdims=True)

    return dict(
        rmse=rms(p - y),
        floor=rms((y[:, 0] - y[:, 1]) / 2),
        zero=rms(y),
        terminal=rms(forecast - final),
        contrast=rms(centered(forecast - final)),
        spread=rms(centered(final)),
        predicted=rms(centered(forecast)),
        regret=float(regret.mean()),
        blind=blind(loss),
        swapped=float(swapped.mean()),
        random=float(loss.mean()),
        outside=float((regret > 0.05).mean()),
        blind_outside=blind(loss > 0.05),
        missed=float((regret > 0).mean()),
        attainable=float(optimal.mean()),
        absolute=float(np.take_along_axis(cost, choices, -1).mean()),
        span=float(span.mean()),
        tied=float((span == 0).mean()),
        switched=float((choices[:, 0] != choices[:, 1]).mean()),
    )


def summary(raw, truth):
    metrics = {"id": contexts.score(raw["id"], truth["id"])}
    if set(truth) == {"id"}:
        return metrics
    if set(truth) != {"id", *GRIDS}:
        raise ValueError("Missing order condition")
    for grid in GRIDS:
        stride = 2 if grid in ("equal", "uneven") else 1
        p, y = (v[grid][:, stride - 1 :: stride] for v in (raw, truth))
        if stride == 2 and not np.array_equal(y, truth["longer"]):
            raise ValueError("Changed end readings")
        metrics[grid] = decision(p, y)
        for k, a, b in zip(
            LAWS, np.split(p, len(LAWS)), np.split(y, len(LAWS)), strict=True
        ):
            metrics[k + "_" + grid] = decision(a, b)
    return metrics


class Device(contexts.Context):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        key = seed if case_seed is None else case_seed
        bank = {"id": mixed(key, eval_size, False)}
        if self.name == "commission_test":
            bank.update(orders(key, eval_size))
        if train_size:
            bank["train"] = mixed(seed, train_size, True)
        return bank


@contextmanager
def installed():
    tasks = {
        name: Device(name, "paths", META + 3, 1, primary, "rmse", 0.25)
        for name, primary in (("commission_dev", "id"), ("commission_test", "longer"))
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {k: (5, 1) for k in tasks}),
        patch.dict(CLOCK, {k: 0.25 for k in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summary),
    ):
        yield
