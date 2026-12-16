"""Reuse each one-input encoder for all controls, then calibrate one output at a time."""

import argparse
from pathlib import Path

import numpy as np
import torch

from contexts import COUNT
from harness.storage import require
from scripts import frozen
from scripts.commission_controls import features
from scripts.rig_data import NAMES, records, windows
from scripts.tank_maps import linear_map

CONDITIONS = (
    "hold",
    "dense",
    "split",
    "mean",
    "previous",
    "switched",
    "quarter",
    "double",
)
FIXED = ("persist", "trend", "static", "integrate", "lag_bank", "filters", "pool")
OMIT = ("none", "first", "second", "third", "fourth")
SOURCES = (
    "rig_data",
    "rig_transfer",
    "tank_maps",
    "commission_controls",
    "context_controls",
    "blend_controls",
)


def schedule(data, condition):
    require(condition in CONDITIONS, "Unknown intervention")
    u, dt, history, _, _ = data[condition == "dense"]
    u = u.copy()
    if condition == "mean":
        u = u.mean(-1, keepdims=True)
    elif condition == "previous":
        u[:, COUNT:] = u[:, COUNT - 1 : COUNT]
    elif condition == "switched":
        u[:, COUNT:] = np.roll(u[:, COUNT:], 1, axis=2)
    if condition == "split":
        u = np.concatenate((u[:, :COUNT], u[:, COUNT:].repeat(4, 1)), 1)
        dt = np.column_stack((dt[:, :COUNT], dt[:, COUNT:].repeat(4, 1) / 4))
    scale = {"quarter": 0.25, "double": 2}.get(condition, 1)
    return u, scale * dt, history


def paths(u, dt):
    """Stack independent control paths, leaving the mode fixed at zero."""
    x = np.zeros((len(u), u.shape[2], u.shape[1], 3))
    x[..., 0] = u.swapaxes(1, 2)
    x[..., 2] = dt[:, None, :]
    return x.reshape(-1, u.shape[1], 3)


def join(v, n):
    return (
        v.reshape(n, -1, *v.shape[1:]).transpose(0, 2, 1, 3).reshape(n, v.shape[1], -1)
    )


def tables(x, net):
    if net is not None:
        yield "net", net.features(torch.from_numpy(x)).numpy()
        return
    u, dt = x[..., 0], 4 * x[..., 2]
    time = np.cumsum(dt, axis=1)
    total = (dt * u).cumsum(1)
    yield "static", u[..., None]
    yield "integrate", np.stack((time, total), -1)
    # Unit impulses seen on the actual grid, with an unknown initial transient.
    scales = np.exp2(np.arange(-2, 6))
    age = time[:, :, None] - time[:, None, :]
    response = -np.expm1(-dt[..., None] / scales)
    kernel = np.exp(-np.maximum(age, 0)[..., None] / scales) * (age >= 0)[..., None]
    lag = np.einsum("bitk,btk,bt->bik", kernel, response, u)
    yield "lag_bank", np.concatenate((np.exp(-time[..., None] / scales), lag), -1)
    for k in ("filters", "pool"):
        yield k, features(x, k == "pool").transpose(0, 2, 1)


def predictions(data, net):
    output = {}
    for condition in CONDITIONS:
        u, dt, h = schedule(data, condition)
        if net is None:
            t = dt.cumsum(1)
            elapsed = t[:, :COUNT] - t[:, :COUNT].mean(1, keepdims=True)
            slope = np.einsum("bi,bis->bs", elapsed, h) / (elapsed**2).sum(
                1, keepdims=True
            )
            trend = (t[:, COUNT:] - t[:, COUNT - 1 : COUNT])[..., None] * slope[:, None]
            output.setdefault("trend", []).append(
                trend[:, 3::4] if condition == "split" else trend
            )
            output.setdefault("persist", []).append(np.zeros_like(data[0][3]))
        for k, basis in tables(paths(u, dt), net):
            a = join(basis, len(h))
            if condition == "split":
                a = a[:, np.r_[0:COUNT, COUNT + 3 : COUNT + 12 : 4]]
            output.setdefault(k, []).append(linear_map(a) @ h)
    return {k: np.stack(v) for k, v in output.items()}


def metrics(pred, y):
    require(
        pred.shape == (len(CONDITIONS), *y.shape) and np.isfinite(pred).all(),
        "Invalid prediction",
    )
    scale = (y * y).mean((0, 1))
    require(np.min(scale) > 0, "Flat channel")
    w = 1 / scale
    common = ((y @ w) / w.sum())[..., None]

    def loss(delta):
        return np.sqrt((delta**2 * w).mean((-3, -2, -1)))

    sensor = np.sqrt(((pred[0] - y) ** 2 * w).mean((0, 1)))
    return dict(zip(CONDITIONS, loss(pred - y), strict=True)) | dict(
        floor=loss(y - common),
        swap=loss(np.roll(pred[0], 1, axis=2) - y),
        joint=np.sqrt(np.sum((pred[0] - y) ** 2) / np.sum(y * y)),
        movement=loss(pred[0] - pred[2]),
        terminal=loss(pred[0][:, -1:] - y[:, -1:]),
        worst=max(sensor),
        **{f"s{i + 1}": v for i, v in enumerate(sensor)},
    )


def evaluate(inputs, net):
    scores, trace = [], {}
    for name, data in inputs.items():
        y = data[0][3]
        preds = predictions(data, net)
        require(
            set(preds) == (set(FIXED) if net is None else {"net"}), "Missing forecasts"
        )
        for key, pred in preds.items():
            trace[name + "_" + key] = pred
            for j, omit in enumerate(OMIT):
                mask = np.ones(len(y), bool)
                if j:
                    mask[np.array_split(np.arange(len(y)), 4)[j - 1]] = False
                scores.append(
                    dict(
                        record=name,
                        control=key,
                        omit=omit,
                        **metrics(pred[:, mask], y[mask]),
                    )
                )
    return scores, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    inputs = {
        k: tuple(windows(u, y, dense) for dense in (False, True))
        for k, (u, y) in records(args.data)
    }
    require(
        tuple(inputs) == NAMES
        and [len(z[0][0]) for z in inputs.values()] == [15, 156, 124, 123],
        "Unexpected windows",
    )
    src = [Path(__file__).with_name(k + ".py") for k in SOURCES]
    frozen.run(
        args.study,
        args.output,
        args.record,
        src,
        lambda _seed, net: evaluate(inputs, net),
    )


if __name__ == "__main__":
    main()
