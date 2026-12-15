import itertools

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from harness import TASKS
from harness.tasks import validate_bank
from volume import ACTUATORS, LAWS, Clock, actuator, commands, flux, installed, reference
from volume.diagnostics import cube, kernel, probes, rank_bound


@pytest.mark.parametrize("law", LAWS)
def test_independent_actuator_and_material_balance(law):
    rng = np.random.default_rng(91)
    x = commands(rng, 3, 18).astype(float)
    x[:, 4, 2] = 2.5
    speeds = reference(x, law)
    y = flux(x, speeds)
    for inputs, v, response in zip(x, speeds, y, strict=True):
        z = 0.0
        pipe = [(1.0, 0.0)]
        for (drive, sign, dt), speed, target in zip(inputs, v, response, strict=True):

            def rhs(_, state):
                e = state[0] - drive
                b = 0 if law == "linear" else 3 * abs(e) ** (1 if law == "abs" else 2)
                return [-2 * e * (1 + b), 1 + 0.6 * state[0]]

            sim = solve_ivp(rhs, (0, dt), [z, 0], rtol=1e-12, atol=1e-14, method="DOP853")
            assert sim.success
            z, volume = sim.y[:, -1]
            assert speed * dt == pytest.approx(volume, abs=2e-12)
            pipe.append((volume, sign))
            mass = 0
            while volume > 0:
                length, value = pipe.pop(0)
                mass += min(length, volume) * value
                if length > volume:
                    pipe.insert(0, (length - volume, value))
                volume -= length
            assert sum(a for a, _ in pipe) == pytest.approx(1, abs=1e-12)
            assert mass == pytest.approx(dt * target, abs=2e-11)


def test_paired_banks_and_held_commands():
    with installed():
        banks = [t.batches(19, 8, 6, case_seed=300) for t in TASKS.values()]
        for task, bank in zip(TASKS.values(), banks, strict=True):
            validate_bank(task, bank)
            other = task.batches(25, 8, 6, case_seed=300)
            for part, (x, y) in bank.items():
                assert torch.equal(banks[0][part][0], x)
                assert torch.equal(x, other[part][0]) == (part != "train")
            x, y = bank["id"]
            for part in ("twice", "four", "held"):
                assert torch.equal(bank[part][0][:, :, 2].sum(1), x[:, :, 2].sum(1))
            held = x.repeat_interleave(4, 1)
            held[:, :, 2] /= 4
            assert torch.equal(bank["held"][0], held)
            torch.testing.assert_close(
                bank["held"][1].reshape(8, 24, 4).mean(-1), y[..., 0], atol=2e-7, rtol=0
            )
            for first, full in zip(bank["id"], bank["long"], strict=True):
                assert torch.equal(first, full[:, :24])


@pytest.mark.parametrize("kind", ACTUATORS)
def test_flow_and_gradients(kind):
    x = commands(np.random.default_rng(10), 2, 15).astype(float)
    x[0, 0, 0] = 0
    u, _, dt = torch.from_numpy(x).unbind(-1)
    coeffs = torch.tensor([1.3, 0.7, 0.4], dtype=torch.double, requires_grad=True)
    speed = actuator(u, dt, kind, *coeffs)
    np.testing.assert_allclose(
        speed.detach(), reference(x, kind, *coeffs.detach().numpy()), atol=5e-14, rtol=0
    )
    assert torch.autograd.gradcheck(lambda p: actuator(u, dt, kind, *p), coeffs, fast_mode=True)
    if kind != "end":
        split = actuator(u.repeat_interleave(4, 1), dt.repeat_interleave(4, 1) / 4, kind, *coeffs)
        torch.testing.assert_close(split.view(2, 15, 4).mean(-1), speed, atol=1e-13, rtol=0)


@pytest.mark.parametrize("kind", ["local", "token_gru", "point_liquid", *ACTUATORS])
def test_tracer_blind_clock(kind):
    torch.manual_seed(137)
    x = torch.from_numpy(commands(np.random.default_rng(22), 3, 24)).double()
    net = Clock(kind, 16).double()
    speed = net.speed(x).detach().numpy()
    y = net(x)
    other = x.clone()
    other[..., 1] *= -1
    assert torch.equal(net.speed(other), net.speed(x))
    assert torch.equal(net(other), -y)
    torch.testing.assert_close(net(x[:, :15]), y[:, :15])
    mat = kernel(x[..., 2].numpy(), speed)
    np.testing.assert_allclose(
        y.detach()[..., 0], np.einsum("ijk,ik->ij", mat, x[..., 1].numpy()), atol=2e-13
    )
    y.square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_all_signs_and_rank():
    x = commands(np.random.default_rng(23), 4, 8).astype(float)
    x[..., 2] *= 3
    dt = x[..., 2]
    a, b = [kernel(dt, reference(x, law)) for law in ("linear", "cubic")]
    assert np.array_equal(a, np.tril(a))
    err = a - b
    signs = np.array(list(itertools.product((-1, 1), repeat=8)))
    values = err @ signs.T
    mse, sup, j, witness = cube(err)
    np.testing.assert_allclose(mse, (values**2).mean((1, 2)))
    np.testing.assert_allclose(sup, np.abs(values).max((1, 2)))
    np.testing.assert_allclose(sup, (err[np.arange(4), j] * witness).sum(1))
    order, rank = probes()
    for law in LAWS:
        high, low = flux(order, reference(order, law))[:, -1]
        expected = {"linear": 0.83554476, "abs": 0.55585753, "cubic": 0.58960472}
        assert high == pytest.approx(expected[law], abs=1e-8) and abs(low) < 1e-14
        v = flux(rank, reference(rank, law))
        np.testing.assert_allclose(v[:, 0], 0.5)
        bound = rank_bound(v[:, -1])
        if law == "linear":
            assert bound < 1e-13
        else:
            assert bound > 0.003
    assert bound == pytest.approx(0.00940331, abs=1e-8)
    a, b = Clock("local", 16).double()(torch.from_numpy(order))[:, -1, 0]
    torch.testing.assert_close(a, b, atol=1e-13, rtol=0)
    with pytest.raises(ValueError):
        kernel(-dt, np.ones_like(dt))


@pytest.mark.parametrize("q", [4, 16, 64])
@pytest.mark.parametrize("bias", [-0.12, -0.01, 0.01, 0.12])
def test_resolution_bound(q, bias):
    t = np.full((1, 2 * q), 1 / q)
    speed = np.ones_like(t)
    row = (kernel(t, speed * (1 + bias)) - kernel(t, speed))[0, -1]
    shift = q * bias / (1 + bias)
    f = shift % 1
    expected = (
        bias**2 * ((q - np.sign(bias)) ** 2 + q**2)
        if abs(shift) <= 1
        else 1 + (1 + bias) ** 2 * ((1 - f) ** 2 + f**2)
    )
    # Cumulative volume sums 2q numbers before rescaling by q.
    assert row @ row == pytest.approx(expected, abs=8 * q**2 * np.finfo(float).eps)
