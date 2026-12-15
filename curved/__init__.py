"""Two extra observation laws with zero marginal evidence and a nonlinear leading score."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import feature
from harness import TASKS

BASE = {"poly": "wave", "local": "radial"}
base_inputs, base_increment = feature.generate, feature.increment


def score(law, u, v):
    if law == "poly":
        return 7 * (5 * u**3 - 3 * u) * (5 * v**3 - 3 * v) / 4
    if law == "local":
        return 5**1.5 * u * v * np.exp(-u * u - v * v)
    raise ValueError(law)


def generate(law, seed, count, split):
    if law not in BASE:
        return base_inputs(law, seed, count, split)
    # Reuse durations, keys and sign transitions. Distinct streams keep the laws independent.
    x, sign, z, flips = base_inputs(BASE[law], seed + 100000, count, split)
    if law == "poly":
        u, w, t = z
        v = 2 * w - 1
    else:
        u, v = z
        u = abs(u)
        rng = np.random.default_rng([28003, seed, feature.SPLITS.index(split)])
        t = rng.random(u.shape)
        z = np.stack((z[0], v, t))
    a = (x[..., :4] @ np.array(feature.GAINS)) * np.sqrt(x[..., -1].astype(float))
    probability = 0.5 + 0.5 * np.tanh(sign * a * score(law, u, v))
    x[..., 4], x[..., 5] = np.where(t < probability, u, -u), v
    return x, sign, z, flips


def increment(law, u, v, a):
    if law in BASE:
        return a * score(law, u, v)
    return base_increment(law, u, v, a)


@contextmanager
def installed():
    tasks = {
        "feature_" + s: feature.Pair("feature_" + s, "paths", 7, 1, "weak", "terminal")
        for s in BASE
    }
    with (
        feature.installed(),
        patch.dict(TASKS, tasks),
        patch.object(feature, "generate", generate),
        patch.object(feature, "increment", increment),
    ):
        yield
