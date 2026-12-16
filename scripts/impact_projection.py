"""Replace a fitted history-dependent velocity by a fixed table without consulting any labels."""

import math
from itertools import product

import torch

from extension.flow import STEP
from harness.storage import require
from impact import models

PAIRS = 512
NETS = tuple("live_" + k for k in models.CELLS)
PARENTS = (*NETS, "table_live", "tied")
HEADS = ("first", "last", "mean", "block", "circle", "unit")
TIMES = (4, 8, 16, 32)


def table(source, angle):
    """Construct four maps from the learned source axes and unit phase directions."""
    values = torch.zeros(4, 2, 2, 2, 2, dtype=angle.dtype)
    a, b = angle.unbind(-1)
    coeff = torch.stack((b, a, a, -b), -1).view(4, 2, 2)
    values[torch.arange(4), 1 - source, :, :, source] = coeff
    return values.view(4, 16)


def true_table(theta):
    t = torch.from_numpy(theta)
    return table(torch.arange(4) // 2, torch.stack((t.cos(), t.sin()), -1))


def project(weights):
    """Infer which coordinate moves separately per type, before any diagnostic scoring."""
    w = weights.view(4, 2, 2, 2, 2)
    options = torch.stack([w[:, 1 - i, :, :, i] for i in (0, 1)], 1)
    source = options.square().sum((2, 3)).argmax(1)
    t = torch.arange(4)
    b = options[t, source]
    keep = torch.zeros_like(w)
    keep[t, 1 - source, :, :, source] = b
    a = (b[:, 0, 1] + b[:, 1, 0]) / 2
    s = (b[:, 0, 0] - b[:, 1, 1]) / 2
    phase = torch.stack((a, s), -1)
    norm = torch.linalg.vector_norm(phase, dim=-1, keepdim=True)
    require(bool((norm > 1e-10).all()), "Unidentified phase")
    return dict(
        block=keep.flatten(1),
        circle=table(source, phase),
        unit=table(source, phase / norm),
    ), source


def matrices(net, command, dt):
    return net.net(torch.cat((command, STEP * dt), -1))


def collapse(net):
    """The four-symbol product law permits exact integration over the training histories."""
    if net.mode == "table":
        mean = 4 * net.table
        return {}, mean, mean[None, None]
    ids = torch.tensor(list(product(range(4), repeat=4)))
    command = torch.eye(4, dtype=torch.float64)[ids]
    weights = matrices(net, command, torch.ones_like(command[..., :1]))
    by_type = torch.stack([weights[ids[:, k] == i, k] for k, i in product(range(4), repeat=2)])
    grouped = by_type.view(4, 4, -1, 16).transpose(1, 2)
    avg = grouped.mean(1)
    mean = avg.mean(0)
    return dict(first=avg[0], last=avg[-1], mean=mean), mean, grouped


def predictor(x, W):
    coefficients = W if W.ndim == 3 else W[x[..., 2:6].argmax(-1)]
    z = models.move(x, coefficients, True)
    return models.project(z, x)[..., 0]


def scores(prediction, y):
    require(bool(torch.isfinite(prediction).all()), "Nonfinite trajectory")
    for n in TIMES:
        y0, y1 = (a[:, n - 1].view(-1, 2) for a in (y, prediction))
        mse = (y1 - y0).square().mean()
        power = y0.diff().square().mean()
        require(float(power) > 0, "No target response")
        yield dict(
            t=n,
            mse=float(mse),
            rmse=math.sqrt(float(mse)),
            response=1 - float((y1 - y0).diff().square().mean() / power),
        )


def distance(weights, goal):
    return float((weights - goal).square().sum(-1).mean())


def local_effects(grouped, mean, truth, A):
    a = A**2 / 12
    total = a * distance(grouped, truth)
    variation = a * distance(grouped, mean)
    bias = a * distance(mean, truth)
    require(
        abs(total - bias - variation) < 1e-10 * (1 + total), "Mean projection is not orthogonal"
    )
    return dict(local=total, context=variation, bias=bias)


def coefficients(net, x):
    if isinstance(net, models.Motion):
        return table(torch.arange(4) // 2, 4 * net.weight)
    if net.mode == "table":
        return 4 * net.table
    return torch.cat([matrices(net, z[..., 2:6], z[..., -1:]) for z in x.split(128)])
