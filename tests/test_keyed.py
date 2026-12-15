import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from harness import TASKS
from harness.tasks import validate_bank
from keyed import LOOKUP, SIZE, commands, episodes, evaluate, installed
from keyed.models import Motion, Retrieve, model, stretch


def test_read_has_to_use_both_keys_and_values():
    x = episodes(np.random.default_rng(9588), 40)
    control = commands(x)
    query = x[:, SIZE, :SIZE].argmax(1)
    row = np.arange(len(x))
    idx = x[:, :SIZE, :SIZE].argmax(2).argsort(1)[row, LOOKUP[query]]
    assert np.array_equal(control[:, SIZE, 0], x[row, idx, SIZE])
    swapped = x.copy()
    swapped[row, idx, SIZE] *= -1
    np.testing.assert_array_equal(swapped[:, SIZE:], x[:, SIZE:])
    assert np.all(evaluate(swapped, "wave")[:, SIZE] * evaluate(x, "wave")[:, SIZE] < 0)
    net = Retrieve(torch.nn.Identity()).double()
    with torch.no_grad():
        net.score.copy_(2 * torch.eye(SIZE)[LOOKUP])
    a = torch.from_numpy(x).double()
    y = net(a)
    torch.testing.assert_close(y, torch.from_numpy(control).double(), rtol=0, atol=1e-14)
    permuted = a.clone()
    permuted[:, :SIZE] = a[:, :SIZE].flip(1)
    torch.testing.assert_close(y, net(permuted))
    for cut in (1, 2, SIZE, SIZE + 1, SIZE + 6):
        torch.testing.assert_close(y[:, :cut], net(a[:, :cut]))


def test_case_alignment_and_task_separation():
    with installed():
        banks = []
        for task in TASKS.values():
            b = task.batches(20777, 16, 32, case_seed=888)
            validate_bank(task, b)
            banks.append(b)
            other = task.batches(20778, 16, 32, case_seed=888)
            assert not torch.equal(b["train"][0], other["train"][0])
            for key, (x, y) in b.items():
                assert torch.equal(x, banks[0][key][0])
                if key != "train":
                    assert torch.equal(y, other[key][1])
                assert torch.all(y[:, :SIZE] == 0)
            x = b["train"][0]
            assert torch.all(x[::2, SIZE + 5, -2] == 0)
            assert torch.all((x[:, SIZE, :SIZE] * x[:, SIZE + 5, :SIZE]).sum(1) == 0)
            reuse = b["reuse"][0]
            assert torch.equal(reuse[:, SIZE, :SIZE], reuse[:, SIZE + 5, :SIZE])
            torch.testing.assert_close(
                b["change_steps"][1][:, -1], b["change"][1][:, -1], rtol=0, atol=2e-7
            )
        assert len(banks) == 5


def test_wave_runge_kutta():
    x = episodes(np.random.default_rng(1500), 1)[:, : SIZE + 7].copy()
    x[0, -1, -1] = 34.0
    q = np.zeros(2)
    path = []
    for u, t in commands(x)[0].astype(float):

        def rhs(_, z):
            a, v = z
            p = (a - u) ** 2 + v * v
            return np.array([-v, a - u]) * (0.93 + 0.95 * p + 0.075 * np.sin(4.4 * p))

        if t:
            sol = solve_ivp(rhs, (0, t), q, method="DOP853", rtol=1.0e-12, atol=1.0e-14)
            assert sol.success
            q = sol.y[:, -1]
        path.append(q[0])
    np.testing.assert_allclose(evaluate(x, "wave")[0], path, rtol=0, atol=5e-10)


@pytest.mark.parametrize("shape", ("warp", "flex"))
def test_semigroup_and_time_zero(shape):
    torch.manual_seed(811)
    net = Motion(shape).double()
    x = torch.tensor([[[0.5, 1.4], [0, 0.89], [-0.2, 0.57], [0.0, 51.1]]], dtype=torch.double)
    prefix = net(x)
    split = x.repeat_interleave(3, 1)
    split[..., 1] /= 3
    torch.testing.assert_close(prefix, net(split)[:, 2::3], rtol=0, atol=2e-11)
    extra = x.clone()
    extra[:, -1, 1] = 0.0
    torch.testing.assert_close(net(extra)[:, -1], prefix[:, -2], rtol=0, atol=2e-14)
    assert torch.autograd.gradcheck(net, x[:, :3].requires_grad_())


def test_coordinate_inverse():
    a = torch.linspace(-2, 2, 23, dtype=torch.double)
    b = a.flip(0) ** 2
    p = a * a + b * b
    c = 1.3 / (1 + 0.2 * p)
    x, y = stretch(a, b, c)
    torch.testing.assert_close(p, x * x + y * y)
    u, v = stretch(x, y, -c / (1 + c * p))
    torch.testing.assert_close(a, u)
    torch.testing.assert_close(b, v)


@pytest.mark.parametrize("kind", ["hybrid", "bank", "single", "rational"])
def test_same_start_and_attention_gradient(kind):
    with installed():
        task = TASKS["keyed_wave"]
        x, y = task.batches(888, 2, 32)["train"]
        previous = None
        for rule in ("input", "scan", "energy"):
            torch.manual_seed(19)
            net = model(task, 32, kind=kind, rule=rule)
            if previous is not None:
                for a, b in zip(previous.parameters(), net.parameters(), strict=True):
                    assert torch.equal(a, b)
            (net(x) - y).square().mean().backward()
            assert net.score.grad.abs().max() > 0
            assert all(
                t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters()
            )
            previous = net
