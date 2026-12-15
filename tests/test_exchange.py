import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from exchange import LAWS, coefficients, installed, samples, simulate
from exchange.models import Model, evolve, phase, rotation
from harness import TASKS
from harness.tasks import validate_bank


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("clock", ["state", "local", "power"])
def test_continuous_flow(law, clock):
    x = samples(np.random.default_rng(3604), 3, 6, 0.01, 0.82)
    x[:, 1, 4] = 0.5
    x[:, 2, 5] = 1.0
    x[:, 3, 5] = 0.0
    params = coefficients(law, 18481)
    offset, g, k = params
    y, p, h = simulate(x, params, clock=clock)
    np.testing.assert_allclose(np.sum(np.abs(h) ** 2, -1), 2, atol=1e-12, rtol=0)
    for i, path in enumerate(x.astype(float)):
        z, v = np.exp(1j * path[0, :2])
        w = 0j
        q = np.array([1.0, 1.0, 0.0])
        for j, row in enumerate(path):
            b = int(row[3])
            t = row[5] * np.pi / 2
            a, s = (v, z) if b else (z, v)
            if clock == "local":
                control = (
                    np.sin(path[j - 1, 5] * np.pi / 2) ** 2 if j and path[j - 1, 3] != b else 1.0
                )
            elif clock == "state":
                control = abs(s) ** 2
            else:
                control = q[1 - b]
            assert abs(control - p[i, j]) < 1e-10
            u = s * np.exp(1j * offset[b]) * (1 + g * (control - 1) / (1 + k * (control - 1) ** 2))

            def step(a, w, direction, dt):
                sol = solve_ivp(
                    lambda t, x: [direction * x[1], -np.conj(direction) * x[0]],
                    (0, dt),
                    np.array([a, w]),
                    rtol=1e-12,
                    atol=1e-14,
                    method="DOP853",
                )
                assert sol.success
                return sol.y[:, -1]

            a, w = step(a, w, -1, np.pi / 2)
            assert abs((step(a, w, u, t * row[4])[0] * s).real - y[i, j]) < 1e-10
            a, w = step(a, w, u, t)
            z, v = (s, a) if b else (a, s)
            np.testing.assert_allclose([z, v, w], h[i, j], atol=1e-10, rtol=0)
            frac = np.sin(t) ** 2
            q[[b, 2]] = np.array([[frac, 1 - frac], [1 - frac, frac]]) @ q[[b, 2]]
    if law != "soft":
        inputs = torch.from_numpy(x).double()
        pred = evolve(inputs, torch.from_numpy(offset), torch.full_like(inputs[..., 0], g), clock)
        np.testing.assert_allclose(pred[..., 0], y, atol=1e-10, rtol=0)


def test_banks_and_late_interventions():
    with installed():
        ref = None
        for task in TASKS.values():
            bank = task.batches(18482, 32, 64, case_seed=3802)
            validate_bank(task, bank)
            a, b = bank["train"]
            assert a.shape == (64, 2, 6)
            _, law, d = task.name.split("_")
            assert torch.all(a[:, 1, -1] == 1)
            assert torch.all(a[:, 1, -2] == (0.5 if d == "mid" else 1))
            assert torch.all(a[:, 0, -1] == 1) == (d == "nominal")
            pars = coefficients(law, 18482)
            clean = simulate(a.numpy(), pars)[0]
            err = b[..., 0].numpy() - clean
            if ref is None:
                ref = err
                case = bank["large8"][0]
            np.testing.assert_allclose(ref, err, rtol=0, atol=1.2e-7)
            assert torch.equal(case, bank["large8"][0])
            assert torch.equal(case[:, :4], bank["large4"][0])
            assert not torch.equal(case[:, :2, :4], a[:32, :, :4])
            for c in ("power", "local"):
                np.testing.assert_array_equal(clean, simulate(a.numpy(), pars, clock=c)[0])
                assert (
                    np.max(
                        np.abs(
                            simulate(case.numpy(), pars, clock=c)[0][:, 2:]
                            - simulate(case.numpy(), pars)[0][:, 2:]
                        )
                    )
                    > 0.01
                )


@pytest.mark.parametrize("kind", ["shared", "swiglu", "liquid", "gru", "affine"])
def test_identical_gradients_and_interior_measurement(kind):
    torch.manual_seed(3724)
    with installed():
        task = TASKS["exchange_line_mid"]
        net = Model(task, 16, kind=kind).double()
        if kind == "shared":
            net.slope.data.fill_(0.35)
        bank = task.batches(18657, 32, 16)
        x, y = [t.double() for t in bank["train"]]
        test = bank["large4"][0].double()

        def train(clock):
            net.clock = clock
            z = net(x)
            return [z, *torch.autograd.grad((z - y).square().mean(), tuple(net.parameters()))]

        target = train("state")
        baseline = net(test)
        assert all(t.isfinite().all() for t in target)
        for alt in ("local", "power"):
            for a, b in zip(train(alt), target, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            assert (net(test) - baseline).abs().max() > 0.00001
        net.clock = "state"
        test[:, 0, 4] = 0.33
        torch.testing.assert_close(net(test)[:, 1:], baseline[:, 1:], atol=0, rtol=0)
        nom = bank["nominal8"][0].double()
        torch.testing.assert_close(net(nom), phase(net.offset, nom), rtol=0, atol=1.0e-12)
        grad = torch.autograd.grad(net(nom).sum(), tuple(net.parameters()))
        assert all((t == 0).all() for t in grad[1:])


def test_second_order_response_and_derivatives():
    x = torch.from_numpy(samples(np.random.default_rng(301), 4, 5, 0.03, 0.8)).double()
    offset = torch.tensor([0.17, -0.23], dtype=torch.double, requires_grad=True)
    rate = torch.full_like(x[..., 0], 0.33, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: evolve(x, a, b, "state"), (offset, rate))
    p = torch.tensor([0.0, 1e-12, 0.89], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a: rotation(a, a.new_tensor([0.7, 0.8, 1.2])), (p,))
