"""Check every signed bank and record fitted observation, power, rate and feedback."""

import argparse
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from harness.storage import require
from scripts import feature_scores as original
from signed import G, SYSTEMS, Scalar, generate, installed, posterior, response


@lru_cache
def grid(name, order):
    nodes, weights, _ = original.grid("wave", order)
    target = response(SYSTEMS[name][0], *nodes.numpy().T)
    np.testing.assert_allclose([weights @ target, weights @ target**2], [0, 1], atol=1e-13, rtol=0)
    return nodes, weights, target


def moments(name, net, order):
    nodes, w, target = grid(name, order)
    f = net.score(nodes).flatten().detach().numpy()
    norm = np.sqrt(w @ f**2)
    row = dict(
        mean=w @ f,
        norm=norm,
        correlation=w @ (target * f) / norm if norm else 0.0,
        power=float(net.score.power()),
    )
    if isinstance(net.base, Scalar):
        rate, strength = net.base.coefficients()
        row.update(
            rate=float(rate),
            strength=float(strength),
            score_rmse=np.sqrt(w @ (f - G * target) ** 2),
        )
    require(np.isfinite(list(row.values())).all(), "Nonfinite measurement")
    return row


def run(root, out):
    with (
        patch.object(original, "installed", installed),
        patch.object(original, "generate", generate),
        patch.object(original, "posterior", posterior),
        patch.object(original, "moments", moments),
    ):
        original.run(root, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
