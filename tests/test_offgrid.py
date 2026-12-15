from fractions import Fraction

import pytest
import torch

from fractional import model
from offgrid import Intervals, RULES, advance
from offgrid.tableau import apply, tableau
from scripts.check_tableau import identities, tree_counts


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_algebra(m):
    for t in (m - 1, m, m + 1, m - Fraction(1, 3), m + Fraction(2, 5)):
        identities(t, m)
    assert tree_counts(m - Fraction(1, 3), m) == [1, 1, 2, 4, 9, 20, 48, 115][: 2 * m]
    with pytest.raises(ValueError):
        tableau(m + 2, m)


@pytest.mark.parametrize("kind", ["affine", "gru", "liquid"])
def test_checkpoint_equivalence(kind):
    torch.manual_seed(3482)
    cell = model(None, 12, kind=kind).cell.double()
    x = torch.randn(3, 5, 12, dtype=torch.float64, requires_grad=True)
    dt = torch.ones_like(x[..., :1])
    target = cell(x, dt)
    args = (x, *cell.parameters())
    grad = torch.autograd.grad(target.square().sum(), args)
    twice = cell(x.repeat_interleave(2, 1), dt.repeat_interleave(2, 1))[:, 1::2]
    for rule in RULES:
        net = Intervals(cell, rule)
        y = net(x, dt)
        assert torch.equal(y, target)
        for a, b in zip(grad, torch.autograd.grad(y.square().sum(), args), strict=True):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(net(x, 2 * dt), twice, atol=1e-12, rtol=1e-12)
        assert not net(x, 0 * dt).any()
        with pytest.raises(ValueError):
            net(x, -dt)


def test_stages_on_nonlinear_and_affine_maps():
    t = torch.arange(17, dtype=torch.double) / 8
    h = torch.linspace(-1, 1, 17, dtype=torch.double, requires_grad=True)
    for degree in (2, 4):
        rule = f"staged{degree}"

        def delta(x):
            return x * x / 5 - x / 2 + (1 if isinstance(x, torch.Tensor) else Fraction(1)) / 8

        y, calls = advance(delta, h, t, rule)
        target = [
            float(apply(delta, Fraction(x.item()), Fraction(u.item()), 1 if u < 1 else degree // 2))
            for x, u in zip(h, t, strict=True)
        ]
        torch.testing.assert_close(
            y, torch.tensor(target, dtype=torch.double), atol=1e-14, rtol=1e-14
        )
        assert calls == (2 if degree == 2 else 5)
        for method in (rule, f"newton{degree}"):
            z, _ = advance(delta, h, torch.ones_like(h), method)
            torch.testing.assert_close(torch.autograd.grad(z.sum(), h)[0], 0.5 + 0.4 * h)

        def affine(x):
            return -1.4 * x + 0.7

        staged, _ = advance(affine, h, t, rule)
        newton, _ = advance(affine, h, t, f"newton{degree}")
        torch.testing.assert_close(staged, newton, atol=1e-14, rtol=1e-14)


def test_nonlinear_nonexpansivity():
    torch.manual_seed(779)
    q, _ = torch.linalg.qr(torch.randn(6, 6, dtype=torch.float64))
    x = torch.randn(2048, 6, dtype=torch.float64)
    y = x + 0.01 * torch.randn_like(x)
    t = torch.rand(2048, 1, dtype=torch.float64) * 2

    def delta(h):
        return (h @ q).abs() - h

    for method in ("staged2", "staged4"):
        a, _ = advance(delta, x, t, method)
        b, _ = advance(delta, y, t, method)
        assert ((a - b).norm(dim=-1) <= (x - y).norm(dim=-1) + 1e-12).all()


@pytest.mark.parametrize("degree", [2, 4])
def test_error_order(degree):
    # Exact smooth flow of y' = -y^3 at a fixed initial state.
    x = torch.tensor(0.6, dtype=torch.double)
    t = torch.tensor(1.5, dtype=torch.double)
    errors = []
    for duration in (0.05, 0.025, 0.0125):

        def flow(v, tau):
            return v * torch.rsqrt(1 + 2 * tau * v**2)

        y, _ = advance(lambda z: flow(z, duration) - z, x, t, f"staged{degree}")
        errors.append(abs(y - flow(x, t * duration)).item())
    assert 2 ** (degree + 0.6) < errors[-2] / errors[-1] < 2 ** (degree + 1.2)
