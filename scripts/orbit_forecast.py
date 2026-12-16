"""Physical forecast, consistency and frozen-solver diagnostics for orbit models."""

import math
from copy import copy

import numpy as np
import torch
from scipy.integrate import solve_ivp

import orbits
from charted import OrbitModel
from harness.storage import require
from orbits.models import Field, periodic

TIMES = ("one", "second", "short", "long")
HORIZONS = ("long", "far")
SIZES = (1, 4, 16, 64)
FRAMES = (("learned", "physical"), ("average", "fourier"))


def velocity(z, law):
    (a, b, c), (alpha, beta, gamma, rate), k = law
    x, y = z.T

    def wave(w, t):
        p = math.tau * t[:, None] * orbits.MODES
        v = np.cos(p) * w[:, 0] + np.sin(p) * w[:, 1]
        dv = math.tau * orbits.MODES * (np.cos(p) * w[:, 1] - np.sin(p) * w[:, 0])
        return v.sum(1), dv.sum(1)

    A, da = wave(a, x)
    B, db = wave(b, y + A)
    C, dc = wave(c, x + B)
    t = math.tau * k * (y + A + C)
    du = 1 + alpha + beta * np.cos(t) + gamma * np.sin(t)
    dy1 = -rate * np.sin(t) / (math.tau * k) - dc * du
    dx = du - db * dy1
    return np.column_stack((dx - 1, dy1 - da * dx))


def queries(seed, family, design, n=128):
    rng = np.random.default_rng([45309, seed])
    x = rng.random((n, 2))
    # Draw jitter on an independent stream so the test times agree across designs.
    second = orbits.spacing(
        design, "id", np.r_[np.arange(n), n + rng.random(n)], np.random.default_rng([45310, seed])
    )[n:]
    t = np.stack([np.ones(n), second, rng.random(n), 2 + rng.random(n)])[..., None]
    r = (3 - t[:3]) * rng.random((3, n, 1))
    total = np.stack((t[3], 7 + 2 * rng.random((n, 1))))
    law = orbits.system(seed, family)

    def target(h):
        starts = np.broadcast_to(x, h.shape[:-1] + (2,)).reshape(-1, 2)
        return orbits.exact(starts, h.ravel(), law).reshape(*h.shape[:-1], 2)

    data = dict(x=x, t=t, r=r, goal=target(t), velocity=velocity(x, law), total=total)
    for k in SIZES:
        ratios = rng.uniform(0.75, 1.25, (k, *total.shape))
        tau = total * ratios / ratios.sum(0)
        data[f"steps{k}"] = tau
        data[f"target{k}"] = target(tau.cumsum(0))
        np.testing.assert_allclose(tau.sum(0), total, atol=3e-14, rtol=0)
    return {k: torch.from_numpy(v) for k, v in data.items()}


def step(net, x, t):
    """Apply the first-position map, with one independent call per state."""
    return net.main(x.reshape(-1, 1, 2), t.reshape(-1, 1, 1)).reshape(x.shape) / orbits.SCALE


def derivative(net, x):
    times = x.new_tensor([2**-13, 2**-14, 2**-15])[:, None, None].expand(-1, len(x), 1)
    rate = step(net, x.expand(*times.shape[:-1], 2), times) / times
    coarse, fine = 2 * rate[1:] - rate[:-1]
    return fine, (fine - coarse).abs().max().item()


def rollout(net, x, h, history=False):
    pos = x.expand(*h.shape[1:-1], 2).reshape(-1, 2)
    shape = h.shape[:-1] + (2,)
    z, past, path = pos, [], []
    for dt in h.reshape(len(h), -1, 1):
        state = z.remainder(1.0)
        if history:
            past = (past + [(state, dt)])[-8:]
            states, times = (torch.stack(columns, 1) for columns in zip(*past, strict=True))
            change = net.main(states, times)[:, -1] / orbits.SCALE
        else:
            change = step(net, state, dt)
        z = z + dt * x.new_tensor([1.0, 0.0]) + change
        path.append(change)
    return torch.stack(path).reshape(shape).cumsum(0)


def physical(net, z):
    if isinstance(net, OrbitModel):
        model = copy(net)
        if model.frame == "learned":
            model.frame = "physical"
        return model.perturbation(z)
    return net.net.net(periodic(z)) / orbits.SCALE


def integrate(net, x, t, *, check=False):
    """Adaptive integration of the continuous field in a common time parameter."""
    z = x.reshape(-1, 2)
    h = t.reshape(-1, 1)
    model = copy(net)
    unit = z.new_tensor([1.0, 0.0])
    transform = isinstance(net, OrbitModel) and hasattr(net, "chart") and not check
    if transform:
        y1, u, v = net.coords(z)
        model.frame = "learned"
        initial = torch.cat((u, v), -1)
    else:
        initial = z
        if isinstance(net, OrbitModel) and hasattr(net, "chart"):
            model.frame = "physical"

    def rhs(s, y):
        state = torch.from_numpy(y.reshape(-1, 2))
        f = model.perturbation(state) if isinstance(model, OrbitModel) else physical(model, state)
        return (h * (unit + f)).numpy().ravel()

    tol = 2e-12 if check else 2e-10
    result = solve_ivp(
        rhs,
        (0.0, 1.0),
        initial.numpy().ravel(),
        method="DOP853",
        rtol=tol,
        atol=tol * 0.1,
        t_eval=[1.0],
    )
    require(result.success, result.message)
    delta = torch.from_numpy(result.y[:, -1].reshape(-1, 2)) - initial
    if transform:
        delta = model.undo(z, y1, u, delta)
    return (delta - unit * h).reshape(x.shape), result.nfev


def scores(p, y):
    error = p - y
    return error.square().mean().sqrt().item()


def columns(names, p, y):
    return {k: scores(a, b) for k, a, b in zip(names, p, y, strict=True)}


def scaled_error(t, p):
    return ((3 - t) * p.square()).mean().sqrt().item()


@torch.no_grad()
def assess(net, q, check=False):
    net.eval().double()
    x, t, r = q["x"], q["t"], q["r"]
    z = x.expand(len(t), -1, 2)
    p = step(net, z, t)
    rate, delta = derivative(net, x)
    row = columns(TIMES, p, q["goal"])
    row.update(velocity=scores(rate, q["velocity"]), derivative_delta=delta)
    full = step(net, z[:3], t[:3] + r)
    tail = step(net, (z[:3] + t[:3] * x.new_tensor([1.0, 0.0]) + p[:3]).remainder(1.0), r)
    raw = dict(prediction=p, rate=rate, full=full, tail=tail)
    for i, name in enumerate(TIMES[:3]):
        row["defect_" + name] = scaled_error(t[i], full[i] - p[i] - tail[i])
    for history in [False, True] if getattr(net, "token", False) else [False]:
        label = "window" if history else "path"
        for k in SIZES:
            out = rollout(net, x, q[f"steps{k}"], history)
            raw[label + str(k)] = out
            truth = q[f"target{k}"]
            for i, name in enumerate(HORIZONS):
                key = f"{label}_{name}_{k}"
                row[key] = scores(out[-1, i], truth[-1, i])
                row[key + "_peak"] = (out[:, i] - truth[:, i]).abs().max().item()
    variants = []
    if isinstance(net, OrbitModel) or isinstance(getattr(net, "net", None), Field):
        f = physical(net, x)
        row["velocity_delta"] = (rate - f).abs().max().item()
        accurate, calls = integrate(net, z, t)
        raw.update(adaptive=accurate, field=f)
        row["evaluations"] = calls
        row.update({"adaptive_" + k: v for k, v in columns(TIMES, accurate, q["goal"]).items()})
        if check:
            test, n = integrate(net, z[:, :8], t[:, :8], check=True)
            raw["check"] = test
            row["check_evaluations"] = n
            row["solver_delta"] = (accurate[:, :8] - test).abs().max().item()
        if isinstance(net, OrbitModel):
            other = copy(net)
            for frame in next(pair for pair in FRAMES if net.frame in pair):
                for k in (2, 4, 8):
                    other.frame, other.steps = frame, k
                    u = step(other, z, t)
                    if (frame, k) == (net.frame, net.steps):
                        require(torch.equal(u, p), "Original solver changed")
                    raw[f"{frame}_{k}"] = u
                    miss = columns(TIMES, u, accurate)
                    variants.append(
                        dict(
                            frame=frame,
                            steps=k,
                            **columns(TIMES, u, q["goal"]),
                            **{"solver_" + j: v for j, v in miss.items()},
                        )
                    )
    require(all(torch.isfinite(a).all() for a in raw.values()), "Nonfinite forecast")
    return row, variants, raw
