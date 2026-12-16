"""Hold the commands and fitted models fixed while changing response onset and sign."""

import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import torch

from commission import decision
from contexts import COUNT, NOISE
from harness.storage import require
from scheduling import ORDERS
from scripts import frozen
from scripts.commission_controls import features

SOURCES = (
    "arrival_transfer",
    "tank_maps",
    "commission_controls",
    "context_controls",
    "blend_controls",
)
FIXED = ("filters", "pool")
SHAPES = ("exponential", "rational", "finite")
ONSET = ("fast", "immediate", "delayed")
SIGNS = {"average": 1, "difference": -1}
SENSORS = tuple(product(SHAPES, ONSET, SIGNS))
GRIDS = ("short", "longer")


def experiment(seed, n=64):
    """One public command sequence per pair, two latent orientations per device."""
    rng = np.random.default_rng([961217, seed])
    half = rng.uniform([0.24, 0.56], [0.36, 0.84], (n, 2))
    s = rng.integers(2, size=(n, 2))
    orientation = np.stack((s, 1 - s), 1)
    noise = rng.normal(0, NOISE, (n, COUNT))
    history = np.stack(
        (
            rng.uniform(-1, 1, (n, COUNT)),
            rng.integers(2, size=(n, COUNT)),
            rng.uniform(0.175, 0.325, (n, COUNT)),
        ),
        -1,
    )
    levels = rng.uniform(0.55, 1, (n, 1, 1)) * ORDERS
    switch = np.broadcast_to(
        np.abs(rng.integers(2, size=(n, 1, 1)) - [0, 1, 0]), levels.shape
    )
    q = rng.random((n, 1, 1))
    query = np.stack(
        [
            np.stack((levels, switch, np.broadcast_to(duration, levels.shape)), -1)
            for duration in (0.175 + 0.15 * q, 0.56 + 0.08 * q)
        ],
        1,
    )
    return history, query, half, orientation, noise


def step(shape, z):
    if shape == "exponential":
        return -np.expm1(-np.log(2.0) * z)
    if shape == "rational":
        return z / (1 + z)
    if shape == "finite":
        return np.minimum(0.5 * z, 1.0)
    raise ValueError(shape)


def cumulative(shape, onset, x):
    if onset == "fast":
        x = 2 * x
    elif onset == "delayed":
        x = x * x
    elif onset != "immediate":
        raise ValueError(onset)
    return step(shape, x)


def responses(paths, half, orientation):
    """Return each endpoint for both twins. The last two axes are paths and steps."""
    paths = paths.reshape(len(half), -1, paths.shape[-2], 3)
    u, m, dt = paths.transpose(3, 0, 1, 2)[:, :, None, None]
    d = (
        dt
        * (0.5 + np.abs(m - orientation[..., None, None]))
        / half[:, None, :, None, None]
    )
    end = np.cumsum(d, axis=-1)
    age = np.maximum(end[..., None] - end[..., None, :], 0)
    start = np.concatenate((np.zeros_like(end[..., :1]), end[..., :-1]), -1)
    past = np.maximum(end[..., None] - start[..., None, :], 0)
    out = []
    for shape, onset in product(SHAPES, ONSET):
        w = cumulative(shape, onset, past) - cumulative(shape, onset, age)
        require(
            w.min() >= -1e-14 and w.sum(-1).max() <= 1 + 1e-13, "Invalid interval mass"
        )
        a, b = np.moveaxis((w * u[..., None, :]).sum(-1), 2, 0)
        out.extend((a + sign * b) / 2 for sign in SIGNS.values())
    return np.stack(out)


@lru_cache(maxsize=1)
def devices(seed, n):
    history, query, half, orientation, noise = experiment(seed, n)
    signal = responses(history, half, orientation)[..., 0, :]
    truth = responses(query, half, orientation).reshape(len(SENSORS), n, 2, 2, 6, 3)
    return dict(
        history=history,
        query=query,
        half=half,
        orientation=orientation,
        noise=noise,
        signal=signal,
        readings=signal + noise[:, None, :],
        truth=truth,
    )


def linear_map(net, history, query):
    def encode(u):
        if isinstance(net, str):
            require(net in FIXED, "Unknown reference")
            return features(u, net == "pool").transpose(0, 2, 1)
        return net.features(torch.from_numpy(u)).numpy()

    a = encode(history)
    b = encode(query.reshape(-1, 3, 3)).reshape(len(a), -1, a.shape[-1])
    gram = a @ a.swapaxes(-1, -2) + 0.001 * a.shape[-1] * np.eye(COUNT)
    return b @ np.linalg.solve(gram, a).swapaxes(-1, -2)


def score(p, y):
    row = decision(p.reshape(-1, 3, 1), y.reshape(-1, 3, 1))
    values = y[..., -1]
    top = np.argmax(p[..., -1], axis=-1, keepdims=True)
    span = np.ptp(values, axis=-1, keepdims=True)
    shortfall = (values.max(-1, keepdims=True) - values) / np.where(span > 0, span, 1)
    row["peak"] = float(np.take_along_axis(shortfall, top, -1).mean())
    row["peak_blind"] = float(shortfall.mean(1).min(-1).mean())
    return row


def evaluate(seeds, net, n=64):
    scores, arrays = [], {}
    for seed in seeds:
        x = devices(seed, n)
        if net is None:
            arrays.update({f"{seed}_{k}": v for k, v in x.items()})
        for method in FIXED if net is None else ("net",):
            weights = linear_map(
                method if net is None else net, x["history"], x["query"]
            )
            predictions = (x["readings"] @ weights.swapaxes(-1, -2)).reshape(
                x["truth"].shape
            )
            arrays[f"{seed}_{method}_map"] = weights
            arrays[f"{seed}_{method}_predictions"] = predictions
            for i, sensor in enumerate(SENSORS):
                clean = float(np.sqrt(np.mean(x["signal"][i] ** 2)))
                for j, grid in enumerate(GRIDS):
                    r = score(predictions[i, :, :, j], x["truth"][i, :, :, j])
                    scores.append(
                        dict(
                            case_seed=seed,
                            control=method,
                            sensor="_".join(sensor),
                            grid=grid,
                            clean=clean,
                            **r,
                        )
                    )
    return scores, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    seeds = frozen.BLOCKS[args.study.name]
    src = [Path(__file__).with_name(k + ".py") for k in SOURCES]
    frozen.run(
        args.study,
        args.output,
        args.record,
        src,
        lambda seed, net: evaluate([seed] if seed else seeds, net),
    )


if __name__ == "__main__":
    main()
