import math

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

import orbits
from harness import get_task
from harness.tasks import validate_bank
from orbits.models import Chart, Predictor, integral


def reference(x, t, law):
    (a, b, c), (offset, beta, gamma, rate), order = law

    def wave(coef, v):
        p = 2 * math.pi * np.arange(1, 5) * v
        return np.cos(p) @ coef[:, 0] + np.sin(p) @ coef[:, 1]

    def velocity(t, z):
        p = 2 * math.pi * order * z[1]
        return [
            1 + offset + beta * np.cos(p) + gamma * np.sin(p),
            -rate * np.sin(p) / (2 * math.pi * order),
        ]

    def unwrap(u, v):
        y = v - wave(c, u)
        x = u - wave(b, y)
        return np.array([x, y - wave(a, x)])

    y = x[1] + wave(a, x[0])
    u = x[0] + wave(b, y)
    v = y + wave(c, u)
    np.testing.assert_allclose(unwrap(u, v), x, atol=2e-15)
    r = solve_ivp(velocity, (0, t), (u, v), method="DOP853", atol=1e-13, rtol=1e-13)
    assert r.success
    return unwrap(*r.y[:, -1]) - x - [t, 0]


@pytest.mark.parametrize("family", orbits.FAMILIES)
def test_integrals_and_composition(family):
    law = orbits.system(43991, family)
    rng = np.random.default_rng(43998)
    x = rng.random((22, 2))
    t = rng.random(22) * 3
    actual = orbits.exact(x, t, law)
    np.testing.assert_allclose(
        actual, [reference(v, h, law) for v, h in zip(x, t, strict=True)], atol=2e-11
    )
    if family == "two":
        return
    model = Chart("joint").double()
    with torch.no_grad():
        model.raw.copy_(torch.tensor(law[0]) * model.j[:, None])
        a, b, c, r = law[1]
        model.offset.fill_(a)
        model.speed.copy_(torch.tensor([b, c]))
        model.rate.fill_(np.arctanh(r / 1.6) / 4)
    rate = torch.tensor(t[:, None])
    initial = torch.tensor(x)
    step = model(initial, rate)
    torch.testing.assert_close(step, torch.tensor(actual), rtol=1e-11, atol=1e-12)
    left = model(initial, rate / 3)
    mid = initial + left + rate / 3 * initial.new_tensor([1.0, 0.0])
    torch.testing.assert_close(step, left + model(mid, 2 * rate / 3), rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("rate", [0.0, -1e-6, 0.88, -0.4])
def test_rate_derivative(rate):
    v = torch.linspace(-1, 1, 17, dtype=torch.double)
    t = torch.linspace(0, 2.99, 17, dtype=torch.double)
    r = v.new_tensor(rate, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: torch.stack(integral(v, t, x)), (r,))


def test_blind_design_and_start_isolation():
    with orbits.installed():
        banks = {}
        for d in orbits.DESIGNS:
            for f in ("plus", "minus"):
                task = get_task(f"orbits_{f}_{d}")
                bank = task.batches(43991, 16, 32)
                validate_bank(task, bank)
                banks[f, d] = bank
                x, y = bank["train"]
                assert (x[..., -1] == 1).sum() == 128
                torch.testing.assert_close(x[..., :2], banks["plus", "half"]["train"][0][..., :2])
                assert torch.all(y[x[..., -1] == 1] == 0)
                for split in ("short", "tiny", "gap", "long"):
                    assert torch.equal(bank[split][1], banks[f, "half"][split][1])
            for split in ("train", "id"):
                assert torch.equal(banks["plus", d][split][1], banks["minus", d][split][1]) == (
                    d == "half"
                )
            assert not torch.equal(banks["plus", d]["short"][1], banks["minus", d]["short"][1])


def test_penalty_is_training_only():
    with orbits.installed():
        task = get_task("orbits_moving_pair")
        x, _ = task.batches(43991, 8)["id"]
        torch.manual_seed(43991)
        a = Predictor(task, 32, "direct")
        torch.manual_seed(43991)
        b = Predictor(task, 32, "consistent")
        torch.testing.assert_close(a(x)[..., :2], b(x)[..., :2])
        assert b(x)[..., 2:].abs().max() > 0
        b.eval()
        other = x.clone()
        other[..., 2:4] = 0
        torch.testing.assert_close(a(x), b(other))
        torch.testing.assert_close(b(x), b(other))
