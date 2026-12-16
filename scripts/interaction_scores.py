"""Score terminal queries under paired monotone changes of the two channels."""

import argparse
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from harness.storage import require
from interactions import LAWS, generate, installed, score
from scripts import feature_scores as original

base_grid, base_verify, base_measure = original.grid, original.verify, original.measure


@lru_cache
def grid(law, order):
    nodes, w, _ = base_grid("wave", order)
    target = score(law, *nodes.numpy().T)
    np.testing.assert_allclose([w @ target, w @ target**2], [0, 1], rtol=0, atol=1e-11)
    return nodes, w, target


def midpoint(x, segments, arrival=False):
    b, n, c = x.shape
    require(n % segments == 0, "Unequal segments")
    m = n // segments
    y = x.reshape(-1, m, c)
    if arrival:
        rank = np.stack([(y[:, :j] < y[:, j : j + 1]).sum(1) for j in range(m)], axis=1)
        size = np.arange(1, m + 1)[None, :, None]
    else:
        rank = np.argsort(np.argsort(y, axis=1), axis=1)
        size = m
    return ((2 * rank + 1) / size - 1).reshape(b, n, c)


def variants(law, seed, split, x, z):
    # The sensor transformations and sorting happen before rounding for the network.
    values = np.stack(
        (np.copysign(z[0], x[..., 0]), 2 * z[1] - 1)
        if law == "poly"
        else (2 * z[0] - 1, np.copysign(z[1], x[..., 1])),
        axis=-1,
    )
    np.testing.assert_array_equal(values.astype(np.float32), x)
    rng = np.random.default_rng([29873, seed, LAWS.index(law), int(split == "weak")])
    shift = rng.normal(size=values.shape)
    result = {split + "_shift": shift}
    for segments in (1, 4, 16) if split == "weak" else (4,):
        size = len(values[0]) // segments
        raw = np.tanh(np.arctanh(values) + np.repeat(shift[:, ::size], size, axis=1))
        require(
            (np.diff(np.sort(raw, axis=1), axis=1) > 0).all(), "Ties after sensor transformation"
        )
        rank = midpoint(raw, segments)
        np.testing.assert_array_equal(rank, midpoint(values, segments))
        result[f"{split}_raw{segments}"] = raw.astype(np.float32)
        result[f"{split}_rank{segments}"] = rank.astype(np.float32)
        if segments == 4:
            result[split + "_pooled"] = midpoint(raw, 1).astype(np.float32)
            result[split + "_arrival"] = midpoint(raw, 4, True).astype(np.float32)
    return result


def verify(law, seed, bank):
    truth = base_verify(law, seed, bank)
    for k in ("mild", "weak"):
        truth.update(variants(law, seed, k, bank[k][0][..., 4:6].numpy(), truth[k + "_draws"]))
    return truth


@torch.no_grad()
def measure(net, law, bank, truth, pred, batch):
    row, arrays = base_measure(net, law, bank, truth, pred, batch)
    for k in ("mild", "weak"):
        x, y = bank[k]
        target = y[:, -1, 0].double().numpy()
        cases = {k + "_cpu": x[..., 4:6].numpy()} | {
            key: v
            for key, v in truth.items()
            if key.startswith((k + "_raw", k + "_rank", k + "_pooled", k + "_arrival"))
        }
        for label, values in cases.items():
            inputs = x.clone()
            inputs[..., 4:6] = torch.from_numpy(values)
            last = torch.cat([net(part)[:, -1, 0] for part in inputs.split(batch)]).numpy()
            arrays[label] = last
            row[label] = original.rmse(last.astype(float), target)
            row[label + "_sign_mse"] = np.mean(
                (last.astype(float) - truth[k + "_sign"][:, -1]) ** 2
            )
            if label == k + "_cpu":
                row[label + "_gap"] = np.max(abs(last.astype(float) - pred[k][:, -1, 0]))
    require(np.isfinite(list(row.values())).all(), "Nonfinite intervention")
    return row, arrays


def run(root, out):
    with (
        patch.object(original, "installed", installed),
        patch.object(original, "generate", generate),
        patch.object(original, "grid", grid),
        patch.object(original, "verify", verify),
        patch.object(original, "measure", measure),
    ):
        original.run(root, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
