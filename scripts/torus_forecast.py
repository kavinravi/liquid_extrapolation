"""Dense trajectories and interchanging numerical schemes on periodic physical fields."""

from copy import copy

import numpy as np
import torch
from scipy.integrate import solve_ivp

import torus
from charted import OrbitModel
from filon import Filon, Residual
from harness.storage import require
from orbits.models import Field
from scripts import orbit_forecast as fo, torus_scores
from torus.models import Flexible, Line


def exact(x, times, law):
    n = len(x)

    def rhs(_, flat):
        a, b = torus.field(*torch.from_numpy(flat.reshape(2, n)), law)
        return torch.stack((a, b)).numpy().ravel()

    sol = solve_ivp(
        rhs, (0, 9), x.T.ravel(), dense_output=True, method="DOP853", rtol=2e-12, atol=2e-13
    )
    require(sol.success and np.min(times) >= 0 and np.max(times) <= 9, "Invalid path")
    # Evaluate each initial point at its own collection of irregular times.
    all_values = sol.sol(times.ravel()).reshape(2, n, -1, n)
    y = all_values.diagonal(axis1=1, axis2=3).transpose(1, 2, 0) - x
    y[..., 0] -= times
    return y


def queries(seed, family, drift, n=128):
    rng = np.random.default_rng([46519, seed])
    law = torus.system(seed, family, drift)
    x = rng.random((n, 2))
    t = np.stack(
        (np.ones(n), 1 + (np.arange(n) + rng.random(n)) / n, rng.random(n), 2 + rng.random(n))
    )
    r = (3 - t[:3]) * rng.random((3, n))
    total = np.stack((t[3], 7 + 2 * rng.random(n)))
    u, v = torus.field(*torch.from_numpy(x.T), law)
    data = dict(
        x=x,
        t=t[..., None],
        r=r[..., None],
        total=total[..., None],
        velocity=torch.stack((u - 1, v), 1).numpy(),
    )
    times = [t]
    for k in fo.SIZES:
        weights = rng.uniform(0.75, 1.25, (k, 2, n))
        dt = weights / weights.sum(0) * total
        data[f"steps{k}"] = dt[..., None]
        times.append(dt.cumsum(0).reshape(-1, n))
        np.testing.assert_allclose(dt.sum(0), total, atol=3e-14, rtol=0)
    targets = exact(x, np.concatenate(times), law)
    data["goal"] = targets[:4]
    offset = 4
    for k in fo.SIZES:
        end = offset + 2 * k
        a = targets[offset:end].reshape(k, 2, n, 2)
        data[f"target{k}"] = a
        np.testing.assert_allclose(a[-1], data["target1"][0], atol=3e-13, rtol=0)
        offset = end
    check_times = np.concatenate((t[:, :8], total[1:, :8]))
    data["check"] = torus_scores.reference(
        np.tile(x[:8], (5, 1)), check_times.ravel(), law
    ).reshape(5, -1, 2)
    np.testing.assert_allclose(
        data["check"],
        np.concatenate((data["goal"][:, :8], data["target1"][0, 1:, :8])),
        atol=5e-9,
        rtol=0,
    )
    return {k: torch.from_numpy(v) for k, v in data.items()}


def physical(net, x):
    if isinstance(net, Flexible):
        other = copy(net)
        other.frame = "physical"
        return other.perturbation(x)
    return fo.physical(net, x)


def accurate(net, z, t, check=False):
    if not isinstance(net, Flexible):
        return fo.integrate(net, z, t, check=check)
    if not check:
        y1, u, v = net.coords(z)
        p, n = fo.integrate(net.field, torch.cat((u, v), -1), t)
        step = t * net.unit
        return net.undo(z, y1, u, p + step) - step, n
    model = copy(net)
    model.frame = "physical"

    def rhs(_, flat):
        x = torch.from_numpy(flat.reshape(-1, 2))
        return ((model.perturbation(x) + net.unit) * t.reshape(-1, 1)).numpy().ravel()

    sol = solve_ivp(
        rhs, (0, 1), z.numpy().ravel(), method="DOP853", rtol=2e-12, atol=2e-13, t_eval=[1.0]
    )
    require(sol.success, sol.message)
    return torch.from_numpy(sol.y[:, -1].reshape(z.shape)) - z - net.unit * t, sol.nfev


def replacements(task, net):
    if hasattr(net, "chart"):
        prefix = "flex_" if isinstance(net, Flexible) else ""
        for frame in ("physical", "learned"):
            for steps in (2, 4, 8):
                other = copy(net)
                other.frame, other.steps = frame, steps
                yield prefix + frame + "_" + str(steps), other
        return
    band = int(net.k.max())

    def variants():
        for steps in (4, 8):
            for frame in ("fourier", "average"):
                yield frame, OrbitModel(task, 32, frame=frame, steps=steps, band=band)
            yield "mean", Line(task, 32, rule="mean", steps=steps, band=band)
        for rule, steps in (("tangent", 4), ("rk4", 2), ("rk4", 4), ("iterate", 2)):
            yield rule, Line(task, 32, rule=rule, steps=steps, band=band)
        yield "residual", Residual(task, 32, steps=2, band=band)
        for drift in ("mean", "unit", "zero"):
            yield f"picard_{drift}_4", Filon(task, 32, drift=drift, steps=2, rounds=4, band=band)

    for name, other in variants():
        other.double().eval()
        other.load_state_dict(net.state_dict())
        yield name + ("_small_" if band == 2 else "_") + str(other.steps), other


def partition(p, accurate, truth):
    a, d = accurate - truth, p - accurate
    out = {}
    for k, b, c, y, z in zip(fo.TIMES, a, d, p, truth, strict=True):
        aa = b.square().mean()
        dd = c.square().mean()
        cross = 2 * (b * c).mean()
        torch.testing.assert_close(aa + dd + cross, (y - z).square().mean(), atol=1e-20, rtol=1e-10)
        out.update(
            {
                f"adaptive_{k}": float(aa.sqrt()),
                f"solver_{k}": float(dd.sqrt()),
                f"cross_{k}": float(cross),
            }
        )
    return out


@torch.no_grad()
def assess(task, arm, net, q, check=False):
    net.eval().double()
    x, t, r = q["x"], q["t"], q["r"]
    z = x.expand(len(t), -1, 2)
    p = fo.step(net, z, t)
    v, delta = fo.derivative(net, x)
    row = fo.columns(fo.TIMES, p, q["goal"])
    row.update(
        velocity=fo.scores(v, q["velocity"]),
        derivative_delta=delta,
        reference_delta=(q["check"][:4] - q["goal"][:, :8]).abs().max().item(),
        reference_far_delta=(q["check"][4] - q["target1"][0, 1, :8]).abs().max().item(),
    )
    full = fo.step(net, z[:3], t[:3] + r)
    tail = fo.step(net, (z[:3] + t[:3] * x.new_tensor([1.0, 0.0]) + p[:3]).remainder(1.0), r)
    raw = dict(prediction=p, rate=v, full=full, tail=tail)
    for i, k in enumerate(fo.TIMES[:3]):
        row["defect_" + k] = fo.scaled_error(t[i], full[i] - p[i] - tail[i])
    for history in range(1 + int(getattr(net, "token", False))):
        label = "window" if history else "path"
        for k in fo.SIZES:
            out = fo.rollout(net, x, q[f"steps{k}"], history)
            raw[label + str(k)] = out
            err = out - q[f"target{k}"]
            for i, name in enumerate(fo.HORIZONS):
                key = f"{label}_{name}_{k}"
                row[key] = err[-1, i].square().mean().sqrt().item()
                row[key + "_peak"] = err[:, i].abs().max().item()
    variants = []
    shared = isinstance(net, (OrbitModel, Flexible))
    if shared or isinstance(getattr(net, "net", None), Field):
        f = physical(net, x)
        row["velocity_delta"] = (v - f).abs().max().item()
        a, n = accurate(net, z, t)
        raw.update(adaptive=a, field=f)
        row.update(evaluations=n, **partition(p, a, q["goal"]))
        if check:
            b, m = accurate(net, z[:, :8], t[:, :8], check=True)
            raw["check"] = b
            row.update(check_evaluations=m, solver_delta=(a[:, :8] - b).abs().max().item())
        if shared:
            for rule, other in replacements(task, net):
                torch.testing.assert_close(physical(other, x), f, atol=2e-14, rtol=2e-14)
                u = fo.step(other, z, t)
                if arm == rule:
                    require(torch.equal(u, p), "Changed original solver")
                raw["swap_" + rule] = u
                variants.append(
                    dict(
                        deploy=rule,
                        **fo.columns(fo.TIMES, u, q["goal"]),
                        **{"solver_" + k: v for k, v in fo.columns(fo.TIMES, u, a).items()},
                    )
                )
    require(all(torch.isfinite(v).all() for v in raw.values()), "Nonfinite diagnostic")
    return row, variants, raw
