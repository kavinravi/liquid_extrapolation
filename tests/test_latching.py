"""Calibration, finite challenge, state ranges and worst-case readout checks."""

from collections import Counter
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.integrate import solve_ivp
import torch

from harness import TASKS, build_model
from harness.evaluation import check_model, check_training
from harness.plan import assignment
from harness.tasks import validate_bank
from latching import installed
from latching.data import (
    TASK_NAMES,
    TESTS,
    ordinary,
    ideal,
    system,
    simulate,
    summarize,
)
from latching.cells import RULES, change
from scripts.peak_bound import repeats
from fractions import Fraction

CFG = json.loads(Path("configs/peak_pilot.json").read_text())


@pytest.mark.parametrize("drag", [True, False])
def test_distances(drag):
    params = system(170)
    basis, k, mix, bend = params
    raw = ordinary(np.random.default_rng(671), 3, 12, basis)
    observed = simulate(raw, params, drag)
    for inputs, truth in zip(raw.astype(float), observed, strict=True):
        h = 0.0
        for (u, v, m, _, dt), expected in zip(inputs, truth[:, 0], strict=True):
            x = np.clip(u * basis[0, 0] + v * basis[0, 1], -1, 1)

            def ode(_, y):
                d = np.clip(y, x, x + 1) - y
                return (k + mix * m) * d * (1 + bend * abs(d) ** 0.5 if drag else 1.0)

            sol = solve_ivp(ode, (0, dt), [h], method="DOP853", rtol=1e-10, atol=1e-11)
            assert sol.success
            h = sol.y[0, -1]
            assert abs(h - expected) < 1e-7


def test_probes():
    assert CFG["tasks"] == list(TASK_NAMES)
    assert len(CFG["models"]) == 57
    assert Counter(assignment(t, s, 4) for t in TASK_NAMES for s in CFG["seeds"]) == {
        i: 4 for i in range(4)
    }
    with installed():
        for n in TASK_NAMES:
            task = TASKS[n]
            bank = task.batches(124, 5, 20)
            validate_bank(task, bank)
            assert bank.pop("train")[0][..., 4].max() <= 1
            raw = {k: y.numpy() for k, (_, y) in bank.items()}
            scores = summarize(raw, raw)
            for k, (d, count, radius) in TESTS.items():
                assert count == repeats(Fraction(2 * radius))
                assert scores[k]["robust"] < 2e-6
                x, y = bank[k]
                clean, plus, minus = x.chunk(3)
                assert len(clean) == 4 * (d + 1) and x.shape[1] == 2 + (d + 1) * count
                assert not clean[..., 3].any() and (clean[..., 4] == 16).all()
                for other, mult in [(plus, 1), (minus, -1)]:
                    v = other.clone()
                    v[:, -1, 3] -= mult * radius
                    torch.testing.assert_close(clean, v, rtol=0, atol=0)
                for a, b in zip(clean[::2], clean[1::2], strict=True):
                    torch.testing.assert_close(a[:1], b[:1])
                    torch.testing.assert_close(a[2:], b[2:])
                    assert not torch.equal(a[1], b[1])
                v = ideal(TESTS[k])
                np.testing.assert_allclose(abs(v[::2] - v[1::2]), 1 / (d + 1))
                first = clean[: 2 * (d + 1) : 2, 1]
                for i, row in enumerate(clean[: 2 * (d + 1) : 2]):
                    for j in range(i):
                        start = 2 + (i - j - 1) * count
                        assert torch.equal(
                            row[start : start + count], first[j].expand(count, -1)
                        )
                assert not clean[:, -5:, :3].any()


@pytest.mark.parametrize("rule", RULES)
def test_registers(rule):
    torch.manual_seed(611)
    h, r, u, nu, eta, t = torch.rand(6, 256, dtype=torch.float64)
    r = 0.08 + 0.84 * r
    c = -r + (1 + 2 * r) * u
    t = t * 5
    nu = nu * 3 + 0.2
    args = c, r, nu, eta
    y = change(h, *args, t, rule)
    assert (y >= -1e-15).all() and (y <= 1 + 1e-15).all()
    torch.testing.assert_close(change(h, *args, t * 0, rule), h, rtol=0, atol=0)
    if rule not in ("frozen", "timeblind"):
        z = change(change(h, *args, t * 0.25, rule), *args, t * 0.75, rule)
        torch.testing.assert_close(z, y, rtol=0, atol=1e-14)
    if rule == "free":
        torch.testing.assert_close(
            change(h, c, r, nu, 1 / r, t, rule),
            change(h, *args, t, "adaptive"),
            rtol=0,
            atol=1e-14,
        )
        torch.testing.assert_close(
            change(h, c, r, nu, r * 0, t, rule),
            change(h, *args, t, "viscous"),
            rtol=0,
            atol=1e-14,
        )


@torch.inference_mode()
@pytest.mark.parametrize(
    "arm", ("cell4_adaptive", "cell4_power", "cell4_affine", "direct4_free")
)
def test_envelope(arm):
    with installed():
        task = TASKS[TASK_NAMES[0]]
        x = task.batches(78, 4)["id"][0][:1]
        if arm.startswith("direct"):
            spec = dict(factory="latching:Direct", kwargs=dict(cell="free", d=4))
        else:
            spec = CFG["models"][arm]
        net = build_model(task, spec, 16).double().eval()
        x = x.double()
        mem = net.memory if arm.startswith("direct") else net.last.sub.memory
        orig = mem.forward
        probe = x.repeat(3, 1, 1)
        probe[1:, -1, 3] = torch.tensor([1.0, -1.0]) / 32
        neutral, high, low = net(probe)[:, -1, 0]
        outputs = []
        for signs in product((-1.0, 1.0), repeat=4):

            def moved(x):
                h = orig(x)
                h[:, -1] += h.new_tensor(signs) / 32
                return h

            with patch.object(mem, "forward", moved):
                outputs.append(net(x)[0, -1, 0])
        torch.testing.assert_close(high, max(outputs), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(low, min(outputs), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(neutral, (high + low) / 2, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", CFG["models"])
def test_arms(name):
    with installed():
        task = TASKS[TASK_NAMES[0]]
        model = build_model(task, CFG["models"][name], 16)
        x = ordinary(np.random.default_rng(207), 8, 12, system(310)[0])
        batch = torch.from_numpy(x)
        check_training(model, task, batch)
        check_model(model, task, batch)
        p = model(batch)
        p.square().mean().backward()
        assert all(
            v.grad is not None and v.grad.isfinite().all()
            for v in model.parameters()
            if v.requires_grad
        )


def test_no_context_bypass():
    with installed(), torch.inference_mode():
        task = TASKS["peak_slide"]
        net = build_model(task, CFG["models"]["cell4_adaptive"], 16).eval()
        x = task.batches(78, 4)["id"][0].double()
        x[:, -5:] = x[0:1, -5:].clone()
        net = net.double()
        with patch.object(
            net.last.sub.memory, "forward", lambda p: p.new_zeros(*p.shape[:2], 4)
        ):
            y = net(x)[:, -1]
        torch.testing.assert_close(y, y[0].expand_as(y), atol=1e-12, rtol=0)


@torch.inference_mode()
def test_exact_threshold_writes_and_guard():
    from latching.cells import Threshold, Memory

    for k, (d, r, delta) in TESTS.items():
        v = torch.from_numpy(ordinary(np.random.default_rng(189), 2, 1, np.eye(2)))
        cell = Threshold(d)
        cell.speed.weight.zero_()
        cell.speed.bias.fill_(100.0)
        v[:, 0, 0] = torch.tensor([0.931, -0.83])
        v[..., 4] = 16.0
        lv = cell.level.sigmoid()
        assert (cell(v)[0, 0].round() == (lv < 0.931)).all()
        with installed():
            t = TASKS["peak_slide"]
            probes = t.batches(901, 4)[k][0].chunk(3)[0]
        for branch in (cell, Memory(d, "input"), Memory(d, "affine")):
            z = branch(probes)[: len(probes) // 2, -1]
            gap = abs(z[::2] - z[1::2]).amax(-1).min()
            assert gap <= 2 * delta + 1e-5


@torch.inference_mode()
@pytest.mark.parametrize("rule", ["liquid", "power"])
def test_extra_transitions(rule):
    from latching.cells import Coupled

    a = Coupled(8, rule)
    b = Coupled(8, rule + "4")
    b.load_state_dict(a.state_dict())
    v = torch.from_numpy(ordinary(np.random.default_rng(403), 3, 8, np.eye(2)))
    sh = v.repeat_interleave(4, 1)
    sh[..., 4] /= 4
    torch.testing.assert_close(a(sh)[:, 3::4], b(v))
