"""Independent checks on the trajectories, liquid rates, memory limits and readouts."""

from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from harness import TASKS, build_model
from harness.evaluation import check_model, check_training
from harness.plan import assignment
from harness.tasks import validate_bank
from scripts.buffer_bound import order
from workload import installed
from workload.clock import travel
from workload.data import PANELS, PORTS, TASK_NAMES, system, summarize, velocity

CFG = json.loads(Path("configs/buffer_pilot.json").read_text())


@pytest.mark.parametrize("name", TASK_NAMES)
def test_data(name):
    assert Counter(assignment(name, s, 4) for s in CFG["seeds"]) == {
        j: 2 for j in range(4)
    }
    with installed():
        t = TASKS[name]
        b = t.batches(844, 13, 19)
        validate_bank(t, b)
        p = PORTS
        x, y = b["id"]
        assert len(b["train"][0]) == 19
        assert not x[:, p:, p : p + 2].any() and not x[:, :p, -3:].any()
        assert not y[:, :p].any() and (0 <= y).all() and (y <= 1).all()
        assert x[:, p:, -1].min() >= 0.05 and x[:, p:, -1].max() <= 0.4
        torch.testing.assert_close(
            y[:, p:], b["pieces"][1][:, p + 3 :: 4], atol=2e-7, rtol=0
        )
        torch.testing.assert_close(x[:, p:], b["swap"][0][:, p:])
        torch.testing.assert_close(y, b["swap"][1])
        c, rho, power = system(name, 844)
        a, b1, b2 = c
        table = {int(row[:p].argmax()): float(row[p]) for row in x[0, :p]}
        h = 0.0
        for event, target in zip(x[0, p:].tolist(), y[0, p:], strict=True):
            setting = table[event.index(1)]
            speed = np.exp(a + b1 * setting + b2 * setting**2)
            destination, _, dt = event[-3:]
            if not rho:
                h = np.clip(h + (1 if destination else -1) * speed * dt, 0, 1)
            else:

                def ode(_, z):
                    gap = destination - z
                    d = np.abs(gap)
                    return (
                        np.sign(gap)
                        * speed
                        * d ** (1 - power)
                        * (-np.expm1(-((d / rho) ** power)))
                    )

                sol = solve_ivp(
                    ode, (0, dt), [h], method="DOP853", rtol=1e-11, atol=2e-13
                )
                assert sol.success
                h = sol.y[0, -1]
            assert abs(h - target.item()) < 1e-7
        raw = {k: z.numpy() for k, (_, z) in b.items() if k != "train"}
        metrics = summarize(raw, raw)
        assert all(r["rmse"] == 0 for r in metrics.values())
        for k, (depth, n, noise) in PANELS.items():
            assert float(order(depth, n)[2]) < 2 * noise
            q, r = b[k]
            assert (q[:, :-1, -2] == 0).all()
            g = q.reshape(3, len(x), 2, q.shape[1], -1)[0]
            assert torch.equal(g[:, 0, :p], x[:, :p]) and torch.equal(
                g[:, 0, -1], g[:, 1, -1]
            )
            assert torch.equal(g[:, 0, p:, -1], g[:, 1, p:, -1])
            assert torch.equal(g[:, 0, p:, :p], g[:, 1, p:, :p])
            assert torch.equal(g[:, 0, p:, -3].sum(1), g[:, 1, p:, -3].sum(1))
            if name == "buffer_hard":
                y0, y1 = r[: 2 * len(x), -1, 0].reshape(len(x), 2).T.numpy()
                amounts = np.linspace(0.32, 0.46, len(x)) if not depth else 0.25
                work = (
                    velocity(q[: 2 * len(x) : 2].numpy(), c)[:, 0]
                    * g[:, 0, p, -1].numpy()
                )
                np.testing.assert_allclose(work, amounts, atol=5e-8)
                np.testing.assert_allclose(y0 - y1, amounts / (1 << depth), atol=1.5e-7)
                assert metrics[k]["pair_fraction"] == 1


@pytest.mark.parametrize("rule", ["variable", "flow", "smooth", "soft"])
def test_continuous_solution(rule):
    rng = np.random.default_rng(7612)
    n = 42
    d, w, rho, gamma = [
        torch.tensor(rng.uniform(lo, hi, n))
        for lo, hi in [(0, 1), (0, 1), (0.001, 0.06), (0.23, 1.35)]
    ]
    if rule in ("flow", "soft"):
        gamma.fill_(1)
    d[:3] = torch.tensor([0.0, 1.0, 0.0])
    w[:2] = 0
    end = travel(d, w, rho, gamma, rule)
    assert (end >= 0).all() and (end <= d + 1e-12).all()
    start = travel(d, 0.29 * w, rho, gamma, rule)
    repeated = travel(start, 0.71 * w, rho, gamma, rule)
    torch.testing.assert_close(end, repeated, atol=1e-12, rtol=1e-11)
    for a, t, r, p, z in zip(
        *[v.tolist() for v in (d, w, rho, gamma, end)], strict=True
    ):

        def ode(_, v):
            if rule in ("variable", "flow"):
                return -v / np.maximum(r, v) ** p
            speed = (
                np.maximum(0, v) ** (1 - p)
                if p < 1
                else np.maximum(1e-20, v) ** (1 - p)
            )
            return speed * np.expm1(-((np.maximum(0, v) / r) ** p))

        sol = solve_ivp(ode, (0, t), [a], rtol=1e-11, atol=1e-12, method="DOP853")
        assert sol.success
        assert abs(z - sol.y[0, -1]) < 5e-9


@pytest.mark.parametrize("rule", ["variable", "smooth", "entry"])
def test_gradients(rule):
    factors = tuple(
        torch.tensor(v, dtype=torch.float64, requires_grad=True)
        for v in (
            [0.84, 0.06, 0.02],
            [0.25, 0.34, 0.1],
            [0.01, 0.04, 0.04],
            [0.8, 0.75, 0.92],
        )
    )
    assert torch.autograd.gradcheck(lambda *v: travel(*v, rule), factors)


def test_uniform_bound_and_refinement():
    rng = np.random.default_rng(956)
    rho = torch.tensor(1 / 512, dtype=torch.float64)
    h = torch.zeros(80, dtype=torch.float64)
    true = h.clone()
    for z, w in zip(
        torch.tensor(rng.integers(2, size=(512, 80)), dtype=torch.float64),
        torch.tensor(rng.uniform(0, 0.52, (512, 80))),
        strict=True,
    ):
        d = (z - h).abs()
        h = z + (1 - 2 * z) * travel(d, w, rho, 1, "flow")
        true = (true + (2 * z - 1) * w).clamp(0, 1)
        assert (h - true).abs().max() <= rho + 1e-12
    d = torch.tensor([0.3, 0.6, 0.9], dtype=torch.float64)
    w = d * 0.9
    exact = travel(d, w, rho, 1, "flow")
    prev = 2.0
    for n in (1, 4, 16, 256):
        gap = (exact - travel(d, w, rho, 1, "frozen", n)).abs().max()
        assert gap < prev
        prev = gap


@pytest.mark.parametrize("name", list(CFG["models"]))
def test_all(name):
    with installed():
        torch.manual_seed(1810)
        t = TASKS["buffer_hard"]
        spec = CFG["models"][name]
        net = build_model(t, spec, 32)
        bank = t.batches(22, 6)
        x, y = bank["id"]
        check_model(net, t, x)
        check_training(net, t, x)
        yhat = net(x)
        (yhat - y).square().mean().backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in net.parameters()
        )
        assert not yhat[:, :PORTS].any()
        v = x.clone()
        v[:, :PORTS] = v[:, :PORTS].flip(1)
        torch.testing.assert_close(net(v), yhat, atol=5e-6, rtol=1e-5)
        if spec["factory"] == "workload:Graft":
            v = x.clone()
            v[:, PORTS:-1] = x[:, PORTS:-1].flip(1)
            torch.testing.assert_close(
                net.context(v)[:, -1], net.context(x)[:, -1], atol=0, rtol=0
            )
            v = x.clone()
            v[:, PORTS:, -3] = 1 - x[:, PORTS:, -3]
            v[:, PORTS:, -1] *= 4
            torch.testing.assert_close(net.context(v), net.context(x), atol=0, rtol=0)


def test_readout():
    with installed(), torch.no_grad():
        t = TASKS["buffer_hard"]
        x = t.batches(6101, 3)["order"][0][1:2].double()
        a = build_model(
            t, dict(factory="workload:Graft", kwargs=dict(rule="variable", d=4)), 32
        ).double()
        a.last.sub.down.weight.normal_()
        z = a.context(x)
        v = x[:, PORTS:]
        g = a.last.sub
        h = g.memory(a.last.sub_norm(z), v[..., -3:-2], v[..., -1:])[:, -1]
        sign = torch.tensor(
            list(itertools.product([-1.0, 1.0], repeat=4)), dtype=x.dtype
        )
        for j in (0.01, 0.0001):
            ys = a.head(z[:, -1] + g.down(h + sign * j))
            for u, y in [(j, ys.max()), (-j, ys.min())]:
                x[:, -1, -2] = u
                torch.testing.assert_close(a(x)[0, -1, 0], y)
