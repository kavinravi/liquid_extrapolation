import pytest
import torch

from extension.flow import STEP
from fractional import Fixed, Fractional, RULES, installed, interpolate, model, response
from harness import get_task
from harness.plan import digest
from harness.tasks import validate_bank
from latent import summarize


@pytest.mark.parametrize("system", ["cascade", "oscillator", "duffing", "relay"])
def test_fixed_and_variable_durations(system):
    with installed():
        task = get_task("fixed_" + system)
        assert isinstance(task, Fixed)
        bank = task.batches(5927, 16, 16)
        validate_bank(task, bank)
    a = {k: y.numpy() for k, (_, y) in bank.items()}
    assert digest(summarize(a, a))
    for k in ("train", "id"):
        assert (bank[k][0][..., -1] == STEP).all()
    for x, y in zip(bank["mixed"], bank["long"], strict=True):
        assert torch.equal(x, y[:, :24])
    x = bank["double"][0].double()
    z = x.repeat_interleave(2, 1)
    z[..., 2] *= 0.5
    diff = (response(system, x) - response(system, z)[:, 1::2]).abs().max()
    assert diff < 2e-6


@pytest.mark.parametrize("kind", ["gru", "liquid", "affine"])
def test_identical_fitting_grid_and_gradients(kind):
    torch.manual_seed(391)
    cell = model(None, 12, kind=kind).cell.double()
    x = torch.randn(4, 8, 12, dtype=torch.double)
    dt = torch.ones_like(x[..., :1])
    target = cell(x, dt)
    weights = tuple(cell.parameters())
    grad = torch.autograd.grad(target.square().sum(), weights)
    repeated = cell(x.repeat_interleave(2, 1), dt.repeat_interleave(2, 1))[:, 1::2]
    for method in RULES:
        net = Fractional(cell, method)
        if method != "halves":
            y = net(x, dt)
            assert torch.equal(y, target)
            for a, b in zip(grad, torch.autograd.grad(y.square().sum(), weights), strict=True):
                torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
        if method not in ("power", "odds", "fixed"):
            torch.testing.assert_close(net(x, 2 * dt), repeated, atol=1e-12, rtol=1e-12)
        if method != "fixed":
            assert not net(x, 0 * dt).any()
        with pytest.raises(ValueError):
            net(x, 3 * dt)


def test_polynomial_exactness():
    t = torch.linspace(0, 2, 49, dtype=torch.double)
    for degree in (2, 3):

        def f(x):
            return 0.3 * x**degree - 1.5 * x + 4.0

        steps = [f(i + 1) - f(i) for i in range(degree)]
        torch.testing.assert_close(interpolate(f(0), t, *steps), f(t))
