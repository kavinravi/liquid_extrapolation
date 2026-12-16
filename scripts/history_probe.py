"""Two different command histories ending at the very same sensor reading."""

from contextlib import ExitStack

import numpy as np
import torch

from harness.storage import require
from plants import advance, coefficients, LAWS

TASKS = tuple(f"schedule_{law}_hidden" for law in LAWS)
GRIDS = ("ordinary", "longer")


def reflect(step, state, commands):
    """Reflect the penultimate drive along a level set of the last observation."""
    x, y = commands.T
    middle = step(state, x, -2)
    level, _ = step(middle, y, -1)

    def solve(f):
        left, right = np.full_like(x, -1), np.ones_like(x)
        for _ in range(53):
            mid = (left + right) / 2
            below = f(mid) < level
            left, right = np.where(below, mid, left), np.where(below, right, mid)
        return (left + right) / 2

    low = solve(lambda a: step(step(state, a, -2), 1, -1)[0])
    high = solve(lambda a: step(step(state, a, -2), -1, -1)[0])
    require(((low <= x + 1e-11) & (high >= x - 1e-11)).all(), "Empty level set")
    a = np.clip(low + high - x, -1, 1)
    other = step(state, a, -2)
    b = solve(lambda v: step(other, v, -1)[0])
    np.testing.assert_allclose(step(other, b, -1)[0], level, atol=1e-12, rtol=0)

    # Change variables from the last command to the common measurement.
    def jacobian(start, drive):
        return step(start, drive + 1e-18j, -1)[0].imag / 1e-18

    jac = np.stack([jacobian(middle, y), jacobian(other, b)], -1)
    require(np.isfinite(jac).all() and (jac > 0).all(), "Nonpositive derivative")
    return np.stack([a, b], -1), jac[:, ::-1] / jac.sum(1, keepdims=True)


def pairs(law, seed, tail, count=128):
    """Axes of x are grid, problem, action, history, time and feature."""
    require(tail in (0, 1) and count > 0, "Invalid shared tail")
    rng = np.random.default_rng([783910, seed])
    drives = rng.uniform(-1, 1, (count, 8))
    dt = rng.uniform(0.175, 0.325, drives.shape)
    mode = rng.integers(0, 2, drives.shape)
    rates = coefficients(law, seed)

    def step(state, u, j):
        return advance(law, *state, u, mode[:, j], dt[:, j], *rates)

    state = (np.zeros(count), np.zeros(count))
    prefix = []
    for j in range(6 - tail):
        prefix.append(state[0])
        state = step(state, drives[:, j], j)

    def observed(state, u, j):
        value = step(state, u, j - tail)
        if tail and j == -1:
            return step(value, drives[:, -1], -1)
        return value

    change = slice(6 - tail, 8 - tail)
    mirror, w = reflect(observed, state, drives[:, change])
    u = np.repeat(drives[:, None], 2, axis=1)
    u[:, 1, change] = mirror
    y, z = state
    past = [np.repeat(a[:, None], 2, axis=1) for a in prefix + [y]]
    for j in range(-2 - tail, 0):
        y, z = advance(
            law,
            y.reshape(count, -1),
            z.reshape(count, -1),
            u[..., j],
            mode[:, j, None],
            dt[:, j, None],
            *rates,
        )
        if j != -1:
            past.append(y)
    np.testing.assert_allclose(y[:, 0], y[:, 1], atol=1e-12, rtol=0)
    reading = y.mean(1)
    levels = reading.clip(-0.75, 0.75)[:, None] + np.array([-0.25, 0.25])
    query_mode = rng.integers(0, 2, count)
    q = rng.random(count)
    clocks = np.stack([0.175 + 0.15 * q, 0.56 + 0.08 * q])
    shape = (2, count, 2, 2)

    def extend(history, last):
        p = np.broadcast_to(history, (*shape, 8))
        v = np.broadcast_to(last, shape)[..., None]
        return np.concatenate([p, v], axis=-1)

    signal = extend(np.stack(past, -1)[:, None], reading[:, None, None])
    command = extend(u[:, None], levels[:, :, None])
    regime = extend(mode[:, None, None], query_mode[:, None, None])
    length = extend(dt[:, None, None], clocks[:, :, None, None])
    channels = [signal, command] + ([regime] if law == "exchange" else []) + [length]
    x = np.stack(channels, -1)
    truth, _ = advance(
        law,
        signal[..., -1],
        z[:, None, :],
        command[..., -1],
        regime[..., -1],
        length[..., -1],
        *rates,
    )
    np.testing.assert_array_equal(x[:, :, :, 0, -1], x[:, :, :, 1, -1])
    return dict(x=x, truth=truth, weights=w, actuator=z)


def switch_query(x):
    require(x.size(0) % 2 == 0, "Missing matched partner")
    swapped = x[:, -1:].unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
    return torch.cat((x[:, :-1], swapped), 1)


@torch.inference_mode()
def forecasts(net, x):
    """Keep each query's attention history and transplant incoming sublayer states."""

    def before(_cell, args):
        return (switch_query(args[0]), *args[1:])

    def after(_cell, _args, out):
        if isinstance(out, tuple):  # The trunk consumes the GRU sequence only.
            return (switch_query(out[0]), *out[1:])
        return switch_query(out)

    a = torch.from_numpy(x)
    require(
        a.ndim == 6
        and a.shape[3] == 2
        and torch.equal(a[:, :, :, 0, -1], a[:, :, :, 1, -1])
        and torch.equal(a[:, :, :, 0, :, -1], a[:, :, :, 1, :, -1]),
        "Mismatched queries",
    )
    shape = a.shape[:-2]
    ordinary, mixed = [], []
    for batch in a.flatten(0, 3).split(128):
        p = net(batch)
        with ExitStack() as stack:
            for block in (net.first, net.last):
                stack.enter_context(block.sub.register_forward_pre_hook(before))
                stack.enter_context(block.sub.register_forward_hook(after))
            q = net(batch)
        torch.testing.assert_close(p[:, :-1], q[:, :-1], rtol=0, atol=0)
        ordinary.append(p[:, -1, 0])
        mixed.append(q[:, -1, 0])
    return tuple(torch.cat(v).reshape(shape).numpy() for v in (ordinary, mixed))


def actions(y, w, level, best):
    require(
        best.shape == (len(y), 1, 2) and np.isin(best, [0, 1]).all(), "Invalid choices"
    )
    loss = abs(y - level[:, None, None])
    regret = loss - loss.min(axis=1, keepdims=True)
    miss = (regret > 0).astype(float)

    def decision(r):
        floor = (w[:, None, :] * r).sum(-1).min(1).mean()
        observed = (w * np.take_along_axis(r, best, axis=1)[:, 0]).sum(-1).mean()
        return floor, observed

    blind, cost = decision(regret)
    blind_error, wrong = decision(miss)
    return dict(blind_regret=blind, regret=cost, blind_error=blind_error, wrong=wrong)


def measure(y, w, level, pred, swapped=None):
    """Conditional means and differences are orthogonal in weighted squared error."""
    require(
        y.shape == pred.shape == (len(w), 2, 2)
        and w.shape == (len(y), 2)
        and level.shape == (len(y),)
        and (w > 0).all()
        and all(np.isfinite(v).all() for v in (pred, y, w, level)),
        "Bad prediction table",
    )
    np.testing.assert_allclose(w.sum(1), 1, rtol=0, atol=1e-12)
    diff = y[..., 0] - y[..., 1]
    ww = w.prod(1)[:, None]
    variance = np.mean(ww * diff**2)
    require(variance > 0, "No response contrast")
    err = pred - y
    square = np.mean((w[:, None, :] * err**2).sum(-1))
    common = np.mean((w[:, None, :] * err).sum(-1) ** 2)
    contrast = np.mean(ww * (err[..., 0] - err[..., 1]) ** 2)
    require(
        np.isclose(square, common + contrast, rtol=1e-11, atol=1e-15),
        "Bad decomposition",
    )
    best = abs(pred - level[:, None, None]).argmin(axis=1, keepdims=True)
    out = dict(
        blind_rmse=np.sqrt(variance),
        rmse=np.sqrt(square),
        relative=np.sqrt(square / variance),
        common=np.sqrt(common / variance),
        contrast=np.sqrt(contrast / variance),
        **actions(y, w, level, best),
    )

    def slope(v):
        return np.mean(ww * (v[..., 0] - v[..., 1]) * diff) / variance

    out["slope"] = slope(pred)
    if swapped is not None:
        require(swapped.shape == y.shape and np.isfinite(swapped).all(), "Invalid swap")
        out["recurrent"] = (out["slope"] - slope(swapped)) / 2
        out["attention"] = (out["slope"] + slope(swapped)) / 2
        out["swapped"] = np.sqrt(
            np.mean((w[:, None, :] * (swapped - y) ** 2).sum(-1)) / variance
        )
    return out
