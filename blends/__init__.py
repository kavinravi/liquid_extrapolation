"""Responses from two devices behind one readout. Training uses single devices only."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from contexts import COUNT, META, NOISE, KINDS, Context, response, score
from extension import paths
from harness import TASKS
from src.tasks import DIMS
from study.models import CLOCK

GRIDS = (
    "id",
    "mild",
    "longer",
    "equal",
    "uneven",
    "second",
    "mean",
    "difference",
    "gain",
    "rates",
)
READOUTS = {"mean": (0.5, 0.5), "difference": (0.5, -0.5), "gain": (3.0, 0.0)}


def another(kind, x, seed, *, wide):
    """Hold commands fixed and independently draw the device. Flip both modes in each pair."""
    rng = np.random.default_rng([69732 if wide else 69731, seed])
    n = len(x) // 2

    def rate(low, high):
        if wide:
            z = rng.random(n)
            r = np.where(z < 0.5, low - 0.8 + 0.5 * z, high + 0.55 + 0.5 * (z - 0.5))
        else:
            r = rng.uniform(low, high, n)
        return r.repeat(2)

    a, b = rate(1.3, 3.2), rate(1.1, 2.9)
    s = rng.integers(2, size=n).repeat(2)
    s[1::2] = 1 - s[1::2]
    tokens = x.numpy().astype(float)
    prefix = tokens[:, 0, :META].reshape(len(x), COUNT, 4)

    def path(controls):
        return response(kind, *np.moveaxis(controls, 2, 0), a, b, s)

    prefix[..., 2] = path(prefix[..., [0, 1, 3]]) + rng.normal(
        0, NOISE, (n, COUNT)
    ).repeat(2, 0)
    # Do not depend on reshape returning a view.
    tokens[:, 0, :META] = prefix.reshape(len(x), META)
    target = path(tokens[..., META:])
    return torch.from_numpy(tokens.astype("f")), torch.from_numpy(
        target[..., None].astype("f")
    )


class Blend(Context):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        data = super().batches(seed, eval_size, train_size, case_seed=case_seed)
        kind = self.name.split("_")[1]
        key = seed if case_seed is None else case_seed
        x, y = data["longer"]
        xx, yy = data["second"] = another(kind, x, key, wide=False)
        data["rates"] = another(kind, x, key, wide=True)
        for name, (a, b) in READOUTS.items():
            changed = x.clone()
            changed[:, 0, 2:META:4] = a * x[:, 0, 2:META:4] + b * xx[:, 0, 2:META:4]
            data[name] = changed, a * y + b * yy
        return data


def summary(raw, truth):
    if set(truth) != set(GRIDS):
        raise ValueError("Missing device conditions")
    metrics = {k: score(raw[k], truth[k]) for k in GRIDS}
    for k, (a, b) in READOUTS.items():
        expected = a * truth["longer"] + b * truth["second"]
        if not np.array_equal(expected, truth[k]):
            raise ValueError("Changed target mixture")
        combined = a * raw["longer"].astype(float) + b * raw["second"]
        resid = raw[k] - combined
        metrics[k].update(
            defect=float(np.mean(resid**2) ** 0.5), max_defect=float(np.max(abs(resid)))
        )
    return metrics


@contextmanager
def installed():
    tasks = {
        "blend_" + k: Blend(
            "blend_" + k, "paths", META + 3, 1, "difference", "rmse", 0.25
        )
        for k in KINDS
    }
    with (
        patch.dict(TASKS, tasks, clear=True),
        patch.dict(DIMS, {k: (5, 1) for k in tasks}),
        patch.dict(CLOCK, {k: 0.25 for k in tasks}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summary),
    ):
        yield
