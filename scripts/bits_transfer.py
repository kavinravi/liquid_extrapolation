"""One comparison selected from public command paths for an upcoming time interval."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from contexts import COUNT
from harness.storage import require
from scripts import frozen
from scripts.commission_controls import features
from study.run import file_hash

SOURCES = (
    "bits_transfer",
    "tank_maps",
    "commission_controls",
    "context_controls",
    "blend_controls",
)
HISTORY = np.triu_indices(COUNT, 1)
GRIDS = ("water", "ordinary", "novel", "rapid")
FIXED = ("static", "filters", "pool", "response")


def intervals(x):
    i, j = np.triu_indices(x.shape[1], 1)
    return x[:, j] - x[:, i]


def policy(f):
    """Choose a pair per request and another pair shared by all requests."""
    x = intervals(f[:, :COUNT])
    q = intervals(f[:, COUNT - 1 :])
    scalar = q @ x.swapaxes(1, 2)
    denom = (x * x).sum(-1)[:, None, :] + 0.001 * f.shape[-1]
    score = scalar**2 / denom
    require(np.isfinite(score).all(), "Invalid design utility")
    norm = (q * q).sum(-1, keepdims=True)
    relative = np.divide(score, norm, out=np.zeros_like(score), where=norm > 0)
    active = score.argmax(-1)
    passive = np.broadcast_to(relative.sum(1).argmax(-1)[:, None], active.shape)

    def rule(index):
        sign = np.sign(np.take_along_axis(scalar, index[..., None], axis=-1)[..., 0])
        return np.stack((index, sign), -1).astype(np.int8)

    return np.stack((rule(active), rule(passive))), score, scalar / denom


def basis(model, x):
    if not isinstance(model, str):
        return model.features(torch.from_numpy(x)).numpy()
    if model in ("pool", "filters"):
        return features(x, model == "pool").transpose(0, 2, 1)
    if model == "static":
        return x[..., :1]
    require(model == "response", "Unknown control")
    u = x[..., 0]
    dt = 8 * x[..., 2]
    rate = -np.expm1(-dt[..., None] / np.array([0.5, 2, 8, 32]))
    values = []
    y = u[:, 0, None]
    for c, r in zip(u.T, rate.swapaxes(0, 1), strict=True):
        y = y + r * (c[:, None] - y)
        values.append(y)
    return np.concatenate(
        (u[..., None], (dt * u).cumsum(1)[..., None] / 16, np.stack(values, 1)), -1
    )


def evaluate(inputs, checksum, net):
    rows, arrays = [], {}
    for grid, x in inputs.items():
        arrays[grid] = x
        for method in FIXED if net is None else ("net",):
            a = basis(method if net is None else net, x)
            choice, scores, coefs = policy(a)
            rows.append(
                dict(
                    grid=grid,
                    control=method,
                    inputs=checksum,
                    rule=choice.tobytes().hex(),
                )
            )
            for k, v in zip(
                ("choices", "utility", "readout"), (choice, scores, coefs), strict=True
            ):
                arrays[f"{grid}_{method}_{k}"] = v
    return rows, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("commands", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    x = {
        k: np.array(v, dtype=float)
        for k, v in json.loads(args.commands.read_text()).items()
    }
    require(
        set(x) == set(GRIDS)
        and all(
            x[k].shape == shape and np.isfinite(x[k]).all()
            for k, shape in zip(
                GRIDS, [(11, 15, 3), (16, 16, 3), (16, 16, 3), (1, 16, 3)], strict=True
            )
        ),
        "Invalid schedules",
    )
    src = [Path(__file__).with_name(k + ".py") for k in SOURCES]
    frozen.run(
        args.study,
        args.output,
        args.record,
        src,
        lambda seed, net: evaluate(x, file_hash(args.commands), net),
    )


if __name__ == "__main__":
    main()
