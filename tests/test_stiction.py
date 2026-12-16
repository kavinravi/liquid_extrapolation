"""Independent flow, intervention, lower-bound, and wide-time checks."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from harness import TASKS, build_model
from harness.evaluation import check_model, check_training, evaluate
from harness.plan import assignment
from harness.tasks import validate_bank
from stiction import installed
from stiction.cells import RULES, advance
from stiction.data import LAWS, TASK_NAMES, PAIRED, system, simulate, summarize, path

CFG = json.loads(Path("configs/stick_pilot.json").read_text())


@pytest.mark.parametrize("law", LAWS)
def test_system_against_integration(law):
    rng = np.random.default_rng(7130)
    coeff = system(417)
    x = path(rng, 2)
    x[1, -1, 2] = 8
    actual = simulate(law, x, coeff)
    w, gap, rate, pole, bend = coeff
    for row, truth in zip(x.astype(float), actual, strict=True):
        y = np.zeros(12)
        for (u, m, t), v in zip(row, truth, strict=True):

            def ode(_, h):
                d = u + bend * (np.tanh(2 * u) / np.tanh(2) - u) - h[:6]
                e = np.sign(d) * np.maximum(abs(d) - gap, 0)
                if law == "drag":
                    e = 3 * e * abs(e)
                elif law == "linear":
                    e = d
                elif law == "drift":
                    e = 0.88 * e + 0.12 * d
                return np.r_[rate * (0.8 + 0.4 * m) * e, pole * (h[:6] - h[6:])]

            solution = solve_ivp(
                ode, (0, t), y, method="DOP853", rtol=1e-11, atol=2e-13
            )
            assert solution.success
            y = solution.y[:, -1]
            observed = y[6:] if law == "delayed" else y[:6]
            assert abs(observed @ w - float(v[0])) < 2e-9


@pytest.mark.parametrize("rule", ["adaptive", "viscous", "quadratic"])
def test_exact_liquid_flow(rule):
    rng = np.random.default_rng(4101)
    h, c, b = rng.uniform(-1, 1, (3, 31))
    b[:5] = [0, 1e-12, -1e-10, -0.2, 0.9]
    a = rng.uniform(0.2, 3, 31)
    r = 0.65 / (1 + np.exp(0.5 - b))

    def ode(_, v):
        e = c - v
        if rule == "adaptive":
            return np.maximum(a * abs(e) + b, 0) * e
        if rule == "viscous":
            return a * np.sign(e) * np.maximum(abs(e) - r, 0)
        return a * e * np.maximum(0, 1 - (r / np.maximum(abs(e), r)) ** 2)

    t = np.array([0, 1e-7, 0.1, 0.25, 1, 6, 128])
    exact = solve_ivp(
        ode, (0, 128), h, method="DOP853", rtol=1e-11, atol=1e-13, t_eval=t
    )
    assert exact.success
    z = advance(*map(torch.from_numpy, (h, c, a, b, t[:, None])), rule)
    np.testing.assert_allclose(z, exact.y.T, rtol=0, atol=3e-10)


@pytest.mark.parametrize("rule", RULES)
def test_splitting_and_gradients(rule):
    rng = np.random.default_rng(713)
    x = [
        rng.uniform(-1, 1, 89),
        rng.uniform(-1, 1, 89),
        rng.uniform(0.2, 4, 89),
        rng.uniform(-1, 1, 89),
        rng.uniform(0.1, 6, 89),
    ]
    h, c, a, b, t = [torch.tensor(v, requires_grad=True) for v in x]
    one = advance(h, c, a, b, t, rule)
    again = advance(advance(h, c, a, b, 0.32 * t, rule), c, a, b, 0.68 * t, rule)
    if rule in ("timeblind", "frozen"):
        assert (one - again).abs().max() > 0.01
    else:
        torch.testing.assert_close(one, again, rtol=0, atol=1e-10)
    assert (one >= torch.minimum(c, h) - 1e-14).all() and (
        one <= torch.maximum(c, h) + 1e-14
    ).all()
    torch.testing.assert_close(advance(h, c, a, b, t * 0, rule), h, rtol=0, atol=0)
    one.sum().backward()
    for p in (h, c, a, b, t):
        if p.grad is not None:
            assert p.grad.isfinite().all()


def test_state_dependent_retention():
    h = torch.tensor([-0.3, -0.1, 0.1, 0.3], dtype=torch.float64)
    a = torch.full_like(h, 2)
    b = torch.full_like(h, -0.4)
    t = torch.full_like(h, 1e8)
    y = advance(h, 0 * h, a, b, t, "adaptive")
    torch.testing.assert_close(y, h.clamp(-0.2, 0.2), atol=1e-12, rtol=0)
    torch.testing.assert_close(
        advance(h, 0 * h, a, b, t, "positive"), 0 * h, atol=1e-12, rtol=0
    )
    # Freezing the entry rate moves the outer states through the sticking boundary.
    torch.testing.assert_close(
        advance(h, 0 * h, a, b, t, "frozen"), h * (h.abs() < 0.2), atol=1e-12, rtol=0
    )
    assert torch.autograd.gradcheck(
        lambda *args: advance(*args, "adaptive"),
        tuple(z.detach().requires_grad_() for z in (h, h * 0.0, a, h * 0.0, a * 0.3)),
    )


def test_design_and_floors():
    assert CFG["tasks"] == list(TASK_NAMES)
    assert len(CFG["models"]) == 37
    assert Counter(assignment(t, s, 4) for t in TASK_NAMES for s in CFG["seeds"]) == {
        i: 5 for i in range(4)
    }
    with installed():
        task = TASKS["stick_delayed"]
        data = task.batches(42, 51, 100)
        validate_bank(task, data)
    assert data["train"][0][..., 2].max() <= 0.25
    for key, dt in PAIRED.items():
        x, y = [v.numpy().astype(float) for v in data[key]]
        a, b, c, d = x.reshape(4, 51, 12, 3)
        np.testing.assert_array_equal(a[:, -1], b[:, -1])
        np.testing.assert_array_equal(c[:, -1], d[:, -1])
        np.testing.assert_array_equal(x[:102, :-1], x[102:, :-1])
        assert (c[:, -1, 2] == dt).all()
        assert (a[:, -3:-1, 0] > b[:, -3:-1, 0]).all()
        ya, yb, yc, yd = y[:, -1, 0].reshape(4, -1)
        add = (yc - yd) - (ya - yb)
        for k, errors in dict(
            memory=[ya * 0, yb * 0, (yd - yc) / 2, (yc - yd) / 2],
            time=[(yc - ya) / 2, (yd - yb) / 2, (ya - yc) / 2, (yb - yd) / 2],
            additive=[add / 4, -add / 4, -add / 4, add / 4],
        ).items():
            p = y.copy()
            p[:, -1, 0] += np.concatenate(errors)
            r = summarize({key: p}, {key: y})[key]
            assert r["terminal"] == pytest.approx(r[k + "_floor"], abs=1e-14)
            assert r["late"] ** 2 == pytest.approx(
                r["contrast"] ** 2 + r["bias"] ** 2, abs=1e-14
            )


def test_matched_controls():
    with installed():
        for i, rule in enumerate(
            [
                "adaptive",
                "input",
                "positive",
                "frozen",
                "timeblind",
                "viscous",
                "instant",
                "quadratic",
            ]
        ):
            torch.manual_seed(754)
            net = build_model(
                TASKS["stick_slide"], CFG["models"]["interval_" + rule], 32
            )
            weights = net.state_dict()
            if i == 0:
                expected = weights
            else:
                torch.testing.assert_close(weights, expected, atol=0, rtol=0)


@pytest.mark.parametrize("name", CFG["models"])
def test_models(name):
    with installed():
        task = TASKS["stick_drag"]
        model = build_model(task, CFG["models"][name], 16)
        bank = task.batches(117, 9, 8)
        x, y = bank.pop("train")
        check_training(model, task, x)
        check_model(model, task, x)
        (model(x) - y).square().mean().backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all()
            for p in model.parameters()
            if p.requires_grad
        )
        result = evaluate(model, task, bank=bank, batch_size=32)
        assert np.isfinite(result.primary)
        assert set(result.predictions) == set(bank)
        assert result.primary == result.metrics["far"]["terminal"]
        torch.testing.assert_close(
            torch.tensor(result.predictions["far"])[:, :-1].chunk(2)[0],
            torch.tensor(result.predictions["far"])[:, :-1].chunk(2)[1],
            atol=2e-5,
            rtol=1e-4,
        )


@pytest.mark.parametrize("rule", ["power", "liquid", "frozen"])
def test_extra_updates_only_change_hold_solver(rule):
    with installed():
        task = TASKS["stick_drag"]
        x = task.batches(806, 8)["id"][0]

        def make(tag):
            return build_model(task, CFG["models"]["interval_" + rule + tag], 16)

        one, four = make(""), make("4")
        four.load_state_dict(one.state_dict())
        y = x.repeat_interleave(4, 1)
        y[..., 2] /= 4
        # All keys and values are local, so the attention mass composes too.
        torch.testing.assert_close(four(x), one(y)[:, 3::4], atol=2e-6, rtol=2e-5)
