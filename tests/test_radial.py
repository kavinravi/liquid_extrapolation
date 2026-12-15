import numpy as np
import pytest
import torch

from collocation import solve
from radial import Gate, RULES, radius, step, unit
from scripts.radial_contrasts import SPLITS, analyze, comparisons
from scripts.radial_scores import diagnostic, expand


def inputs(n=100):
    g = torch.Generator().manual_seed(53)

    def draw(width=2):
        return torch.rand(n, width, dtype=torch.float64, generator=g)

    z = (draw(4) - 0.5) * 10
    p, q, R, angle = 0.02 + 0.96 * draw(), 0.02 + 0.96 * draw(), 0.02 + draw(), 4 * draw() - 2
    return z, (p, q, R, angle), draw(1)


@pytest.mark.parametrize("method", RULES)
def test_integer(method):
    z, args, t = inputs()
    x = z
    for n in range(3):
        y = step(z, *args, torch.full_like(t, n), method)
        assert torch.equal(y, x)
        x = unit(x, *args)
    r = step(z, *args, t, method)
    assert r.isfinite().all()
    torch.testing.assert_close(r[5:6], step(z[5:6], *(a[5:6] for a in args), t[5:6], method))


@pytest.mark.parametrize("method", ["regular", "polygon"])
def test_clocks(method):
    z, args, t = inputs(400)
    u = 1 - t.roll(1, 0)
    a = step(z, *args, t, method)
    b = step(a, *args, u, method)
    expected = step(z, *args, t + u, method)
    torch.testing.assert_close(b, expected, atol=5e-12, rtol=5e-12)
    torch.testing.assert_close(
        step(a, *args, 1 - t, method), unit(z, *args), atol=5e-12, rtol=5e-12
    )
    assert (radius(a) <= radius(z) + 1e-12).all()


def test_closed_solve():
    z, args, t = inputs(20)
    t.fill_(0.25)

    def f(y):
        return unit(torch.from_numpy(y.copy()), *args).numpy()

    ref, it, _ = solve(f, z.numpy(), 0.25)
    assert it > 5
    np.testing.assert_allclose(step(z, *args, t, "implicit"), ref, atol=1e-12)


def test_optimal_derivative_and_singular_alternative():
    r = torch.tensor([1.0, 1.0625, 1.125], dtype=torch.float64)
    z = torch.stack((r, torch.zeros_like(r)), -1)
    args = [torch.full_like(z[:, 0:1], a) for a in (0.25, 0.875, 1.0, 0.0, 0.5)]
    for method, slope in (("regular", 1.75), ("polygon", 0.875)):
        f = step(z, *args, method)
        torch.testing.assert_close(f[:, 0].diff(), slope * r.diff())
        torch.testing.assert_close(step(f, *args, method), unit(z, *args[:-1]))
    assert (step(z, *args, "implicit")[:, 0].diff() <= r.diff()).all()


@pytest.mark.parametrize("kind", ["free", "linear", "fast", "slow"])
def test_model_gradients(kind):
    x = torch.randn(8, 12, 16)
    g = Gate(16, kind, True)
    t = torch.ones_like(x[..., :1])
    y = g(x, t)
    for method in RULES:
        g.rule = method
        assert torch.equal(y, g(x, t))
        assert torch.equal(g(x, t * 0), torch.zeros_like(x))
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.parameters())
    with pytest.raises(ValueError):
        g(x, t * 2.5)


def test_zero_state_and_underflow():
    z = torch.zeros(8, 4, requires_grad=True)
    _, args, t = inputs(8)
    args = [a.float().requires_grad_() for a in args]
    u = unit(z, *args)
    u.sum().backward()
    assert all(torch.isfinite(a.grad).all() for a in (z, *args))
    for method in RULES:
        assert torch.equal(z, step(z, *args, t.float(), method))


def test_count_crossings_and_decisions():
    block = Gate(8, "fast", True)
    x = torch.randn(3, 10, 8)
    dt = torch.full_like(x[..., :1], 0.5)
    with torch.no_grad():
        stats = expand(diagnostic(block, (x, dt), block(x, dt)))
    assert stats["planes"] == 120 and stats["unsafe"] == stats["expanding"] == 0
    seeds = range(12)
    data = {
        ("case", seed, *model, split): (1.0 if model == ("free", "implicit") else 2.0, True, True)
        for pair in comparisons()
        for model in pair
        for split in SPLITS
        for seed in seeds
    }
    tests, pairs = analyze(data, ["case"], seeds)
    assert sum(t["passes"] for t in tests) == 5 and len(pairs) == 96
    data["case", 5, "free", "implicit", "double"] = (0.0, True, False)
    tests, _ = analyze(data, ["case"], seeds)
    assert all(t["p"] == 1 and not t["passes"] for t in tests)
