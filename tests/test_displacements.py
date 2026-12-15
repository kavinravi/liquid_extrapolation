import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from displacements import FAMILIES, coefficients, histories, installed, simulate
from displacements.models import Damped, model
from harness import TASKS
from harness.tasks import validate_bank
from keyed import commands
from recall import model as old


@pytest.mark.parametrize("law", FAMILIES)
def test_motion(law):
    x = histories(np.random.default_rng(17260), 3, 3)
    params = coefficients(law, 17268)
    w, g, d, b, a, k, phi = params
    q, p = simulate(x, params)
    for i, path in enumerate(commands(x).astype(float)):
        state = np.zeros(2)
        for j, (u, t) in enumerate(path):

            def rhs(s, y):
                e = y - np.array([u, 0])
                r = e @ e
                freq = w + g * r / (1 + b * r) + a * (np.sin(k * r + phi) - np.sin(phi))
                return -d * e + freq * np.array([-e[1], e[0]])

            assert abs(p[i, j] - np.linalg.norm(state - [u, 0]) ** 2) < 1.0e-10
            if t:
                sol = solve_ivp(rhs, (0, t), state, rtol=1e-12, atol=1.0e-14, method="DOP853")
                assert sol.success
                state = sol.y[:, -1]
            assert abs(q[i, j] - state[0]) < 1.0e-10


def test_banks_and_shift_axes():
    with installed():
        first = None
        for task in TASKS.values():
            data = task.batches(17803, 24, 32, case_seed=17647)
            validate_bank(task, data)
            assert task.length == data["train"][0].shape[1] == 8
            if first is None:
                first = data
            for name, (x, y) in data.items():
                assert torch.equal(x, first[name][0])
                assert torch.all(y[:, :4] == 0)
                assert torch.all(x[:, 4::2, 4] == 0)
            z = data["third"][0]
            assert torch.equal(z[:, :-1], data["third_short"][0][:, :-1])
            assert torch.equal(z[:, -1, -1], 64 * data["third_short"][0][:, -1, -1])
            assert torch.all(z[:, 4:10:2, :4].sum(1) <= 1)
            assert torch.equal(z[:, 4, :4], data["reuse"][0][:, 8, :4])
            torch.testing.assert_close(
                data["third"][1][:, -1], data["third_steps"][1][:, -1], rtol=0, atol=2.0e-6
            )
            other = task.batches(17225, 24, case_seed=17647)
            assert torch.equal(z, other["third"][0])
            assert torch.equal(data["id"][1], other["id"][1]) == (task.name == "pulses_anchor")


def test_closed_damping_composition_and_scan():
    torch.manual_seed(301)
    x = histories(np.random.default_rng(17121), 24, 3)
    params = coefficients("decay", 17111)
    w, g, d, *_ = params
    net = Damped("energy").double()
    with torch.no_grad():
        net.raw.copy_(torch.tensor([[(w - 1) / 2], [(g - 0.65) / 4]], dtype=torch.double))
        net.rate.copy_(
            torch.tensor((np.log((d - 1e-5) / (0.12001 - d)) + 1.1) / 6, dtype=torch.double)
        )
    control = torch.from_numpy(commands(x)).double()
    y = net(control)
    np.testing.assert_allclose(y[..., 0].detach(), simulate(x, params)[0], rtol=0, atol=5e-14)
    short = control.repeat_interleave(4, dim=1)
    short[..., 1] /= 4
    torch.testing.assert_close(net(short)[:, 3::4], y, rtol=0, atol=1e-13)
    grad = torch.autograd.grad(y.square().sum(), tuple(net.parameters()))
    assert all(torch.isfinite(g).all() and g.abs().max() > 0 for g in grad)
    net.rule = "scan"
    approx = net(control)
    torch.testing.assert_close(approx[:, :6], y[:, :6])
    assert (approx[:, 6:] - y[:, 6:]).abs().max() > 1.0e-3


@pytest.mark.parametrize(
    "kind,rule", [("single", "energy"), ("basis", "scan"), ("basis", "energy")]
)
def test_zero_duration_prefix(kind, rule):
    with installed():
        task = TASKS["pulses_line"]
        x = task.batches(17590, 11)["id"][0].double()
        torch.manual_seed(3991)
        ref = old(task, 32, kind=kind, read="soft", rule=rule).double()
        torch.manual_seed(3991)
        new = model(task, 32, kind=kind, read="soft", rule=rule).double()
        torch.testing.assert_close(new(x), ref(x))
        for i in range(1, 9):
            torch.testing.assert_close(new(x[:, :i]), ref(x)[:, :i])
        p = torch.autograd.grad(ref(x).sum(), tuple(ref.parameters()))
        q = torch.autograd.grad(new(x).sum(), tuple(new.parameters()))
        torch.testing.assert_close(p, q)
