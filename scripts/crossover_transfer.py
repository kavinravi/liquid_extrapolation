"""Deadline-dependent channel choice from the response to one differential pulse."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import ndtr
import torch

from harness.storage import require
from scripts import frozen
from scripts.commission_controls import features
from scripts.crossover import (
    COUNT,
    DEADLINES,
    GRIDS,
    H,
    LAWS,
    NOISE,
    ORDERS,
    PROBES,
    draws,
    error_map,
    floor,
    observe,
    panel,
    pulse_sum,
)

SOURCES = (
    "crossover",
    "crossover_transfer",
    "tank_maps",
    "commission_controls",
    "context_controls",
    "blend_controls",
)
FIXED = ("sum", "filters", "pool", "prior_linear")


def maps(net):
    """A frozen model plus its readout gives linear maps from prefix to decision contrasts."""
    pulse = np.zeros((2, COUNT, 3))
    pulse[:, 0, 0] = [1, -1]
    pulse[..., 2] = H

    def encode(x):
        if isinstance(net, str):
            require(net in ("filters", "pool"), "Unknown features")
            return features(x, net == "pool").transpose(0, 2, 1)
        return net.features(torch.from_numpy(x)).numpy()

    plus, minus = encode(pulse)
    prefix = np.concatenate((plus, minus), -1)
    delta = []
    for t, count in zip(DEADLINES, (1, 1, 1, 4, 8), strict=True):
        sig = np.zeros((2, count, 3))
        sig[0, :, 0] = 1
        sig[..., 2] = t / count
        on, off = encode(sig)[:, -1]
        delta.append(np.concatenate((on - off, off - on)))
    query = np.stack(delta)
    dim = prefix.shape[1]
    output = {}
    for k, n in PROBES.items():
        a = prefix[:n]
        if k == "tied":
            # The two paths have exactly the same features, so any action contrast is zero.
            output[k] = np.zeros((len(GRIDS), n))
        else:
            output[k] = query @ np.linalg.solve(a @ a.T + 0.001 * dim * np.eye(n), a).T
    return output


def reference_linear():
    """A linear predictor with access to the true generator and class frequencies."""
    params = draws(590803, 8192)
    values = [v for law in LAWS for v in panel(law, params)]
    x = np.concatenate([p for _, p, _ in values])
    y = np.concatenate([q for q, _, _ in values])
    result = {}
    for k, n in PROBES.items():
        a = x[:, :n]
        result[k] = (
            np.zeros((len(GRIDS), n))
            if k == "tied"
            else np.linalg.solve(a.T @ a + len(a) * NOISE**2 * np.eye(n), a.T @ y).T
        )
    return result


def controls():
    return dict(
        sum={k: pulse_sum(k) for k in PROBES},
        filters=maps("filters"),
        pool=maps("pool"),
        prior_linear=reference_linear(),
    )


def score(matrix, clean, noise, truth):
    require(
        matrix.shape == (len(GRIDS), clean.shape[-1]) and np.isfinite(matrix).all(),
        "Invalid coefficients",
    )
    probability = error_map(matrix, clean, truth)
    pred = (clean + NOISE * noise) @ matrix.T
    wrong = (1 - np.sign(pred) * np.sign(truth)) / 2
    a, b = wrong[..., 0], wrong[..., 1]
    return dict(zip(GRIDS, probability.mean((0, 1)), strict=True)) | dict(
        binary=wrong[..., 1].mean(),
        either_wrong=(1 - (1 - a) * (1 - b)).mean(),
        regret=np.mean(np.abs(truth[..., 1]) * probability[..., 1]),
        rmse=np.sqrt(np.mean((truth[..., 1] - pred[..., 1]) ** 2)),
        movement=np.mean(np.abs(pred[..., 3] - pred[..., 1])),
        assignment_floor=floor(clean),
    ), pred


def evaluate(seeds, net):
    rows, trace = [], {}
    methods = controls() if net is None else {"net": maps(net)}
    for method, matrices in methods.items():
        for p, m in matrices.items():
            trace[method + "_" + p] = m
    for seed in seeds:
        params = draws(seed)
        for i, v in enumerate(params):
            trace[f"parameters_{seed}_{i}"] = v
        for law in LAWS:
            designs = panel(law, params)
            for probe, n in PROBES.items():
                paths = [observe(probe, u, v) for _, u, v in designs]
                gap = np.linalg.norm((paths[0][0] - paths[1][0]) / 2, axis=1)
                order_floor = ndtr(-gap / NOISE).mean()
                for order, (target, _, _), clean in zip(
                    ORDERS, designs, paths, strict=True
                ):
                    truth = np.stack((target, -target))
                    for method, matrices in methods.items():
                        r, v = score(matrices[probe], clean, params[-1][:, :n], truth)
                        rows.append(
                            dict(
                                case_seed=seed,
                                control=method,
                                law=law,
                                order=order,
                                probe=probe,
                                order_floor=order_floor,
                                **r,
                            )
                        )
                        trace[f"{seed}_{method}_{law}_{order}_{probe}"] = v
    return rows, trace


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
