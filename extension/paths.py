"""Different observation grids of exactly the same held-control paths."""

import math

import torch

from src.tasks import switching_step

SYSTEMS = ("cascade", "relay", "oscillator")
# name, number of controls, multiple of a training interval, refined measurements per event
GRIDS = (("id", 24, 1, 4), ("x3", 8, 3, 3), ("x8", 3, 8, 8), ("long3", 24, 3, 3))


def evolve(task, state, control, pieces=1, substeps=6):
    y, z = state
    u, mode, duration = control.unbind(-1)
    if task == "cascade":
        return switching_step(y, z, u, mode, duration)
    if task == "oscillator":
        freq = 1.8 + 2.4 * mode
        beta = 0.22 * freq
        omega = freq * math.sqrt(1 - 0.22**2)
        envelope = (-beta * duration).exp()
        c, s = (omega * duration).cos(), (omega * duration).sin() / omega
        err = y - u
        return (
            u + envelope * (err * c + (z + beta * err) * s),
            envelope * (z * c - (freq.square() * err + beta * z) * s),
        )
    if task != "relay":
        raise ValueError(task)
    k = 1 + 2 * mode
    target = (3 * u).tanh()
    h = duration / (pieces * substeps)

    def field(a, b):
        return -a + (1.8 * a + 1.4 * u + 0.4 * b).tanh(), k * (target - b)

    for _ in range(pieces * substeps):
        p, q = field(y, z)
        r, s = field(y + 0.5 * h * p, z + 0.5 * h * q)
        v, w = field(y + 0.5 * h * r, z + 0.5 * h * s)
        m, n = field(y + h * v, z + h * w)
        y = y + h / 6 * (p + 2 * r + 2 * v + m)
        z = z + h / 6 * (q + 2 * s + 2 * w + n)
    return y, z


def observe(task, x, pieces=1, substeps=6):
    y = z = x.new_zeros(len(x))
    out = []
    for token in x.unbind(1):
        y, z = evolve(task, (y, z), token, pieces, substeps)
        out.append(y)
    return torch.stack(out, 1).unsqueeze(-1)


def controls(n, events, factor, seed):
    g = torch.Generator().manual_seed(seed)
    raw = torch.rand((n, events, 3), generator=g, dtype=torch.float64)
    return torch.stack(
        (2 * raw[..., 0] - 1, (raw[..., 1] >= 0.5).double(), factor * (0.18 + 0.12 * raw[..., 2])),
        -1,
    )


def subdivide(x, folds):
    fine = x.repeat_interleave(folds, dim=1)
    fine[..., 2] /= folds
    return fine


def datasets(task, seed, train_size, eval_size):
    offset = 12_000_000 + seed * 100 + SYSTEMS.index(task) * 10
    x = controls(train_size, 24, 1, offset)
    data = {"train": (x.float(), observe(task, x).float())}
    for i, (name, length, factor, folds) in enumerate(GRIDS, 1):
        coarse = controls(eval_size, length, factor, offset + i)
        fine = subdivide(coarse, folds)
        # Integrate on the fine grid, then reuse the very same observation at common endpoints.
        y = observe(task, fine)
        data[name] = (coarse.float(), y[:, folds - 1 :: folds].contiguous().float())
        data[name + "_fine"] = (fine.float(), y.float())
    return data


def model(arm, cfg):
    from .flow import PathModel

    return PathModel(arm, cfg["width"])


def summarize(predictions, targets):
    """All comparisons use measured endpoints, including the refined-prediction controls."""
    import numpy as np

    scores = {}
    for name, _, _, folds in GRIDS:
        y = targets[name].astype(np.float64)
        p = predictions[name].astype(np.float64)
        q = predictions[name + "_fine"][:, folds - 1 :: folds].astype(np.float64)
        if (
            p.shape != y.shape
            or q.shape != y.shape
            or not np.array_equal(y, targets[name + "_fine"][:, folds - 1 :: folds])
        ):
            raise ValueError("Unmatched endpoint arrays")
        scores[name] = dict(
            rmse=np.sqrt(((p - y) ** 2).mean()),
            fine_rmse=np.sqrt(((q - y) ** 2).mean()),
            consistency=np.sqrt(((p - q) ** 2).mean()),
            max_diff=np.abs(p - q).max(),
            zero=np.sqrt((y**2).mean()),
            terminal=np.sqrt(((p[:, -1] - y[:, -1]) ** 2).mean()),
            peak=np.abs(p).max(),
        )
    return scores
