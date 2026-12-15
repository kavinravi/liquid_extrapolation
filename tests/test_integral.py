import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

import cascade.integral as cell


@pytest.mark.parametrize("route", ["rate", "target"])
def test_integral_reference(route):
    g = torch.Generator().manual_seed(81)
    a, u, b, v, k, t = torch.rand(6, 1, 14, 1, generator=g, dtype=torch.double)
    a *= 6
    b *= 5
    b[:, 2:6] = a[:, 2:6]
    t *= 4
    t[:, 1] = 0
    t[:, 7] = 1e-10
    a[:, 6] = 1e-12
    b[:, 9] = 1e-11
    k, u, v = [2 * z - 1 for z in (k, u, v)]
    first, weight, target = cell.transitions(a, u, b, v, k, t, route=route)
    second = cell.affine(weight, target)
    assert first.abs().max() <= 1 and second.abs().max() <= 1
    y = np.zeros(2)
    for i in range(14):
        r, c, p, d, f, h = (float(x[0, i, 0]) for x in (a, u, b, v, k, t))

        def fun(_, y):
            s, z = y
            ds = r * (c - s)
            dz = p * (1 + f * s) * (d - z) if route == "rate" else p * ((d + f * s) / 2 - z)
            return [ds, dz]

        if h:
            ref = solve_ivp(fun, (0, h), y, rtol=1e-12, atol=1e-14, method="DOP853")
            assert ref.success
            y = ref.y[:, -1]
        np.testing.assert_allclose(y, [first[0, i, 0], second[0, i, 0]], atol=3e-12, rtol=2e-11)


@pytest.mark.parametrize("route", ["rate", "target"])
def test_equal_rates_and_subdivision(route):
    g = torch.Generator().manual_seed(71)
    args = torch.rand(6, 2, 3, 2, dtype=torch.double, generator=g) + 0.1
    args[2] = args[0]
    args = args.requires_grad_()

    def run(x):
        _, w, u = cell.transitions(*x, route=route)
        return cell.affine(w, u)

    assert torch.autograd.gradcheck(run, (args,), fast_mode=True)
    fine = (
        args.repeat_interleave(5, 2)
        * torch.tensor([1, 1, 1, 1, 1, 0.2], dtype=torch.double)[:, None, None, None]
    )
    y, z = run(args), run(fine)[:, 4::5]
    torch.testing.assert_close(y, z, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), args)[0],
        torch.autograd.grad(z.sum(), args)[0],
        rtol=1e-9,
        atol=1e-11,
    )


@pytest.mark.parametrize("route", ["rate", "target"])
def test_two_affine_prefixes(monkeypatch, route):
    # Independent pairwise composition at distances 1, 2, 4, ...
    def parallel(w, u):
        a, b = 1 - w, w * u
        offset = 1
        while offset < w.shape[1]:
            b = torch.cat((b[:, :offset], b[:, offset:] + a[:, offset:] * b[:, :-offset]), 1)
            a = torch.cat((a[:, :offset], a[:, offset:] * a[:, :-offset]), 1)
            offset *= 2
        return b

    torch.manual_seed(313)
    model = cell.Integrated(16, clock=0.24, route=route).double()
    x = torch.randn(4, 33, 16, dtype=torch.double, requires_grad=True)
    dt = torch.rand(4, 33, 1, dtype=torch.double, requires_grad=True)
    z = model(x, dt)
    monkeypatch.setattr(cell, "affine", parallel)
    y = model(x, dt)
    torch.testing.assert_close(z, y, rtol=1e-12, atol=1e-12)

    def grads(out):
        return torch.autograd.grad(out.square().sum(), [x, dt, *model.parameters()])

    for a, b in zip(grads(z), grads(y), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)
