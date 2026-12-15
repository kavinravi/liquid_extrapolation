import numpy as np
import pytest
from scipy.integrate import solve_ivp
import torch

from harness import get_task
from harness.tasks import validate_bank
from keyed import LOOKUP, SIZE
from settings import D, LAWS, histories, installed, rate, simulate
from settings.models import model


@pytest.mark.parametrize("law", LAWS)
def test_systems(law):
    with installed():
        task = get_task("settings_" + law)
        b = task.batches(22, 64, 100, case_seed=88)
        validate_bank(task, b)
        x, y = b["joint"]
        for k in ("far", "mild", "split", "exact", "time"):
            assert torch.equal(b[k][0][:, SIZE : -1 if k != "split" else -128], x[:, SIZE:-1])
        assert torch.equal(b["exact"][1], y)
        assert torch.equal(b["split"][0][:, -128:, -1].double().sum(1), x[:, -1, -1].double())
        torch.testing.assert_close(b["split"][1][:, -1], y[:, -1], atol=2e-6, rtol=0)
        assert torch.equal(b["id"][0], task.batches(123, 64, case_seed=88)["id"][0])
        co = b["exact"][0]
        assert torch.all(co[:, :SIZE, SIZE].abs() >= 0.68 - 1e-6)
        assert torch.all(b["train"][0][:, :SIZE, -1] == 0)
        assert torch.all(b["train"][1][:, :SIZE] == 0)
        assert torch.all(b["train"][0][:, SIZE:, SIZE] == 0)
        settings = co[:, :SIZE, :SIZE].transpose(1, 2) @ co[:, :SIZE, SIZE : SIZE + 1]
        ids = co[:, SIZE, :SIZE].argmax(1)
        sel = settings[np.arange(len(x)), LOOKUP[ids], 0]
        tr = simulate(x.numpy(), sel.double().numpy(), law)
        np.testing.assert_allclose(tr, y[..., 0], atol=2e-6, rtol=0)


@pytest.mark.parametrize("law", LAWS)
def test_against_ivp(law):
    x, c, _ = histories(np.random.default_rng(732), 5, "outside")
    for trial in range(3):
        z = np.zeros(2)
        for j in range(SIZE, x.shape[1]):
            u, h = x[trial, j, [SIZE + 1, -1]].astype(float)

            def rhs(t, v):
                delta = v[0] - u
                return rate(delta**2 + v[1] ** 2, c[trial], law) * np.array([-v[1], delta])

            v = solve_ivp(rhs, (0, h), z, method="DOP853", rtol=1e-12, atol=1e-13)
            assert v.success
            z = v.y[:, -1]
            assert abs(simulate(x, c, law)[trial, j] - z[0]) < 1e-10


def test_cancellation():
    x, c, _ = histories(np.random.default_rng(13), 100, "binary")
    assert np.all(abs(c) == D)
    np.testing.assert_array_equal(simulate(x, c, "blind"), simulate(x, c, "open", -1))
    x, c, _ = histories(np.random.default_rng(13), 100, "ternary")
    assert np.min(abs(c**2 - D**2)) > 0.15
    assert np.max(abs(simulate(x, c, "blind") - simulate(x, c, "open", -1))) > 0.01
    with installed():
        a, b = [get_task("settings_" + law).batches(2, 64) for law in ("blind", "open")]
        for group in (a, b):
            assert torch.equal(group["joint"][0], group["opposite"][0])
        for k in ("outside", "joint", "mild", "far", "opposite", "neutral"):
            torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)


def test_recover_slope():
    with installed():
        task = get_task("settings_slope")
        net = model(task, 32, kind="line").double()
        with torch.no_grad():
            net.attention.score[np.arange(SIZE), LOOKUP] = 1.0
            net.attention.net.linear.copy_(
                torch.tensor([[-0.05, 0.105], [0.11, 0.075]], dtype=torch.float64)
            )
        x, y = task.batches(889, 128)["exact"]
        torch.testing.assert_close(net(x.double()), y.double(), atol=2e-6, rtol=0)


def test_four_pass_values_and_gradients():
    with installed(), torch.random.fork_rng():
        torch.manual_seed(59)
        task = get_task("settings_blind")
        a, b = [model(task, 32, kind="basis", rule=r).double() for r in ("energy", "four")]
        with torch.no_grad():
            for p in a.parameters():
                p.normal_(std=0.015)
        b.load_state_dict(a.state_dict())
        bank = task.batches(128, 7, 9)
        for key in ("train", "joint", "split"):
            x = bank[key][0].double()
            p, q = a(x), b(x)
            torch.testing.assert_close(p, q, atol=2e-11, rtol=0)
            torch.testing.assert_close(
                a(x[:, [2, 3, 1, 0, *range(4, x.shape[1])]]), p, atol=1e-12, rtol=0
            )
            ga, gb = (
                torch.autograd.grad(z.sum(), tuple(m.parameters())) for z, m in [(p, a), (q, b)]
            )
            torch.testing.assert_close(ga, gb, atol=3e-9, rtol=1e-11)
            assert all(g.abs().sum() > 0 for g in ga)
