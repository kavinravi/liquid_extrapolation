"""Check the simulator, exact flows, voltage reversal and the conditioning interface."""

from collections import Counter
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
from capacitance import installed
from capacitance.data import PROBES, TIMES, HOLD, profile, move, summarize
from capacitance.clock import Clock


CFG = json.loads(Path("configs/charge_pilot.json").read_text())


@pytest.mark.parametrize("kind", ["curve", "flat", "ridge"])
def test_against_ode(kind):
    rng = np.random.default_rng(8701)
    n = 18
    ps = profile(rng, n, kind)
    x = rng.integers(2, size=n).astype(float)
    y = rng.random(n)
    dt = np.geomspace(0.012, 10.0, n)
    targets = []
    for start, source, t, p in zip(y, x, dt, ps, strict=True):

        def ode(_, h):
            w = 1 - h
            cap = (
                p[0] * w**3 + 3 * p[1] * h * w * w + 3 * p[2] * w * h * h + p[3] * h**3
            )
            return (source - h) / cap

        sol = solve_ivp(ode, (0, t), [start], rtol=1e-11, atol=1e-13, method="DOP853")
        assert sol.success
        targets.append(sol.y[0, -1])
    ref = move(y, x, dt, ps)
    np.testing.assert_allclose(ref, targets, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(
        ref, 1 - move(1 - y, 1 - x, dt, ps[:, ::-1]), rtol=1e-12, atol=1e-12
    )


def traverse(h, x, t, c):
    if x == 0:
        return 1 - traverse(1 - h, 1, t, c[::-1])
    if h >= 1:
        return 1.0
    for i, C in enumerate(c):
        edge = (i + 1) / len(c)
        if edge <= h:
            continue
        if edge == 1 or C * np.log((1 - h) / (1 - edge)) > t:
            return 1 - (1 - h) * np.exp(-t / C)
        t -= C * np.log((1 - h) / (1 - edge))
        h = edge
    raise AssertionError()


@pytest.mark.parametrize("n", [1, 4, 16, 64])
def test_traversal(n):
    torch.manual_seed(7)
    m = 180
    h = torch.rand(m, 1, dtype=torch.double)
    x = torch.randint(0, 2, (m, 1, 1), dtype=torch.double)
    t = torch.rand_like(x) * 4
    h[:4, 0] = torch.tensor([0.0, 1.0, 0.25, 0.5], dtype=torch.double)
    t[4:7] = 0
    c = (torch.rand(m, 1, n, dtype=torch.double) * 4 - 2).exp()
    model = Clock(n, "flow").double()
    got = model(h, x, t, c)[:, -1]
    a = model(h, x, 0.18 * t, c)[:, -1]
    b = model(a, x, 0.82 * t, c)[:, -1]
    torch.testing.assert_close(got, b, atol=5e-13, rtol=0)
    ref = [
        traverse(z.item(), u.item(), v.item(), w[0].numpy())
        for z, u, v, w in zip(h, x, t, c, strict=True)
    ]
    np.testing.assert_allclose(got[:, 0].numpy(), ref, atol=5e-13, rtol=0)


def test_gradients():
    torch.manual_seed(4)
    h = torch.tensor([[0.31], [0.75]], dtype=torch.double)
    x = torch.tensor([[[1.0], [0.0]], [[0.0], [1.0]]], dtype=torch.double)
    c = torch.rand(2, 2, 4, dtype=torch.double, requires_grad=True) + 0.25
    t = torch.rand_like(x, requires_grad=True)
    assert torch.autograd.gradcheck(Clock(4, "flow").double(), (h, x, t, c))


def test_cases():
    assert Counter(assignment("charge_curve", s, 4) for s in CFG["seeds"]) == {
        i: 2 for i in range(4)
    }
    with installed():
        task = TASKS["charge_curve"]
        bank = task.batches(1, 20, 48)
        validate_bank(task, bank)
        assert len(bank["train"][0]) == 48
        assert not bank["train"][0][:, PROBES:, 2:5].any()
        assert bank["train"][0][:, PROBES:, 5].max() <= 0.14
        assert not bank["train"][1][:, :PROBES].any()
        for a, b in zip(bank["long"], bank["swap"], strict=True):
            torch.testing.assert_close(a[:, PROBES:], b[:, PROBES:], atol=0, rtol=0)
        px, py = bank["pulse"]
        w = px.reshape(2, 4, 20, PROBES + 1, 6)
        torch.testing.assert_close(
            w[:, :, :, :PROBES],
            bank["id"][0][:, :PROBES].expand_as(w[:, :, :, :PROBES]),
        )
        assert list(w[0, :, 0, -1, -1].numpy()) == list(
            (HOLD * np.array(TIMES)).astype("f")
        )
        assert (py.reshape(2, 4, 20, -1)[:, 0, :, -1] == w[:, 0, :, -1, 1]).all()
        raw = {k: y.numpy() for k, (_, y) in bank.items() if k != "train"}
        assert all(v["rmse"] == 0 for v in summarize(raw, raw).values())


@pytest.mark.parametrize("name", list(CFG["models"]))
def test_arms(name):
    with installed():
        t = TASKS["charge_curve"]
        model = build_model(t, CFG["models"][name], 32)
        bank = t.batches(1, 4)
        x, y = bank["id"]
        check_model(model, t, x)
        check_training(model, t, x)
        loss = (model(x) - y).square().mean()
        loss.backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
        )
        if name.startswith(("anchor_", "graft_", "both_", "read_", "raw_")):
            w = x.clone()
            w[:, :PROBES] = x[:, :PROBES].flip(1)
            torch.testing.assert_close(model(x), model(w), atol=1e-5, rtol=1e-5)
