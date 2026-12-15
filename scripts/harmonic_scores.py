"""Use the verified paired-channel scorer with the two further laws and finer quadrature."""

import argparse
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from curved import BASE, generate, installed, score
from scripts import feature_scores as original

base_grid = original.grid


@lru_cache
def grid(law, order):
    base = BASE.get(law, law)
    x, w, target = base_grid(base, (2 if base == "wave" else 3) * order)
    if law in BASE:
        u, v = x.numpy().T
        target = score(law, u, v)
        np.testing.assert_allclose([w @ target, w @ target**2], [0, 1], rtol=0, atol=1.0e-11)
    return x, w, target


def run(root, out):
    with (
        patch.object(original, "installed", installed),
        patch.object(original, "generate", generate),
        patch.object(original, "grid", grid),
    ):
        original.run(root, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
