"""Variable-duration interval observations and matched continuous-time cells."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from scipy.integrate import solve_ivp

from delay import signs
from exposure import H, LAWS, Integrator, MeanTask, installed as interval_tasks
from harness import TASKS, build_model
from intervals import Context
from pulses.systems import C
from scripts.clock_witness import schedules
from scripts.duration_embedding import shift
from volume import reference

PLANTS = (*LAWS, "slow", "serial")


def slow(r):
    return 0.8 * r + 1.5 * np.tanh(4 * r)


def signal(x, law):
    if law in ("linear", "abs", "cubic"):
        return reference(x, law) - 1
    if law not in PLANTS:
        raise ValueError(law)
    # On a common unit interval each trajectory has its own physical clock.
    serial = law == "serial"
    n = len(x)
    states = np.zeros(2 * n if serial else n)
    out = []
    for u, _, t in x.astype(float).transpose(1, 2, 0):

        def rhs(_, y):
            a = y[:n]
            if serial:
                z = y[n : 2 * n]
                return np.concatenate(
                    (t * slow(u - a), t * LAWS["cubic"](a - z), 0.4 * a + 0.6 * z)
                )
            speed = slow(u - a) if law == "slow" else LAWS[law](u - a)
            return np.concatenate((t * speed, a))

        sol = solve_ivp(
            rhs,
            (0, 1),
            np.r_[states, np.zeros(n)],
            method="DOP853",
            t_eval=[1.0],
            rtol=2e-13,
            atol=2e-15,
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        states = sol.y[:-n, -1]
        out.append(C * sol.y[-n:, -1])
    return np.stack(out, axis=1)


class VariableTask(MeanTask):
    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        def draw(gen, n, length=24, dt=None):
            x = np.ones((n, length, 3), dtype=np.float32)
            x[..., 0] = gen.uniform(-1, 1, (n, length))
            x[..., 2] = gen.uniform(0.75 * H, 1.25 * H, (n, length)) if dt is None else dt
            return x

        rng = np.random.default_rng([1_868_000_001, seed if case_seed is None else case_seed])
        data = {}
        if train_size:
            data["train"] = draw(np.random.default_rng([1_868_000_000, seed]), train_size)
        x = data["id"] = draw(rng, eval_size)
        data["twice"] = draw(rng, eval_size, 48, H / 2)
        data["four"] = draw(rng, eval_size, 96, H / 4)
        data["long"] = np.concatenate([x, draw(rng, eval_size, 72)], axis=1)
        data["held"] = x.repeat(4, axis=1)
        data["held"][..., 2] *= 0.25
        for key, dt in (("fast", H / 4), ("slow", 2 * H)):
            data[key] = x.copy()
            data[key][..., 2] = dt
        data["persistent"] = x.copy()
        data["persistent"][..., 0] = signs(rng, eval_size, 4).repeat(6, axis=1)
        data["order"] = schedules().astype(np.float32)
        law = self.name.removeprefix("cadence_")
        return {
            key: (
                torch.from_numpy(v[..., ::2].copy()),
                torch.from_numpy(signal(v, law)).float().unsqueeze(-1),
            )
            for key, v in data.items()
        }


@contextmanager
def installed():
    tasks = {
        f"cadence_{k}": VariableTask(f"cadence_{k}", "paths", 2, 1, "four", "rmse", H)
        for k in PLANTS
    }
    with interval_tasks(), patch.dict(TASKS, tasks, clear=True):
        yield


def hinge(m, a, b, dt, radius=0.4):
    """Exact flow with continuous drift and different inner and outer slopes."""
    h = torch.zeros_like(m[:, 0])
    errors, times = [], []
    for center, inner, outer, t in zip(*(z.unbind(1) for z in (m, a, b, dt)), strict=True):
        e = h - center
        over = (e.abs() - radius).relu()
        until = torch.log1p(outer * over / (inner * radius)) / outer
        away = torch.minimum(t, until)
        gap = e + e.sign() * radius * (inner / outer - 1)
        at = e + gap * torch.expm1(-outer * away)
        h = center + at * torch.exp(-inner * (t - away))
        errors.append(e)
        times.append(away)
    # Integrate all intervals together after the endpoint recurrence.
    e, away = torch.stack(errors, 1), torch.stack(times, 1)
    gap = e + e.sign() * radius * (a / b - 1)
    change = -torch.expm1(-b * away)
    at = e - change * gap
    area = e * away + gap * (change / b - away) - at * torch.expm1(-a * (dt - away)) / a
    return h, m + torch.where(dt == 0, e, area / torch.where(dt == 0, 1.0, dt))


def riccati(m, left, right, dt):
    """The rate varies linearly between two positive endpoint values."""
    slope = (right - left) / 2
    rate = left + slope * (1 + m)
    f = torch.exp(-rate * dt)
    age = -torch.expm1(-rate * dt) / rate
    h = torch.zeros_like(m[:, 0])
    errors = []
    for center, decay, weight in zip(*(z.unbind(1) for z in (m, f, slope * age)), strict=True):
        e = h - center
        h = center + decay * e / (1 + weight * e)
        errors.append(e)
    e = torch.stack(errors, 1)
    p = slope * age * e
    small = p.abs() < 1e-3
    ratio = torch.log1p(p) / torch.where(small, 1.0, p)
    ratio = torch.where(small, 1 + p * (-0.5 + p * (1 / 3 + p * (-0.25 + p / 5))), ratio)
    mean = e * age * ratio / torch.where(dt == 0, 1.0, dt)
    return h, m + torch.where(dt == 0, e, mean)


class TwoRates(Integrator):
    def forward(self, x, dt):
        m, left, right = self.net(x).chunk(3, -1)
        a = 0.1 + 12 * (left - 1.7).sigmoid()
        b = 0.1 + 12 * (right - 1.7).sigmoid()
        step = {"hinge": hinge, "riccati": riccati}[self.rule]
        return step(m.tanh(), a, b, dt)[1]


def model(task, width, *, kind):
    if not isinstance(task, VariableTask):
        raise ValueError("Variable durations required")
    view, rule = kind.split("_", 1)
    special = rule in ("hinge", "riccati")
    if view == "local":
        net = Context(width, view, rule)
        if special:
            old = net.cell.measure
            net.cell.measure = TwoRates(width, rule=rule)
            net.cell.measure.net = old.net
        return net
    if view not in ("fixed", "hybrid"):
        raise ValueError(view)
    factory = "cadence:TwoRates" if special else "exposure:Integrator"
    net = build_model(task, dict(cell=factory, kwargs=dict(rule=rule)), width)
    if view == "fixed":
        net.embed.register_forward_pre_hook(shift(0))
    return net
