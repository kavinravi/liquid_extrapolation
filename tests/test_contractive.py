import itertools

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from contractive import Radial, exact, midpoint, reflect


def field(z, a, w, b, r):
    x, y = z
    speed = a + b * max(0.0, 1 - r / max(1.0e-12, np.hypot(x, y)))
    return np.array([-speed * x - w * y, w * x - speed * y])


def test_exact_switch_and_midpoint_residual():
    a, w, b, r = 0.21, 1.43, 1.25, 0.35
    for z, t in itertools.product(
        ([0.0, 0.0], [0.1, 0.05], [1.0, 0.8], [0.35, 0.0]), (0.0, 0.25, 1.0, 4.5, 15.0)
    ):
        args = torch.tensor([*z, a, w, t, b, r], dtype=torch.double)
        y = np.asarray(z) + np.asarray(exact(*args))
        expected = solve_ivp(
            lambda _, x: field(x, a, w, b, r), (0, t), z, rtol=1e-11, atol=1e-13
        ).y[:, -1]
        np.testing.assert_allclose(y, expected, atol=5e-9)
        d = np.asarray(midpoint(*args))
        np.testing.assert_allclose(d, t * field(z + d / 2, a, w, b, r), atol=1e-12)


@pytest.mark.parametrize("solver", ["exact", "midpoint"])
def test_nonexpansion_and_derivatives(solver):
    torch.manual_seed(63598)
    f = exact if solver == "exact" else midpoint
    for nonlinear, mixed in itertools.product((False, True), repeat=2):
        cell = Radial(12, nonlinear=nonlinear, mixed=mixed, solver=solver).double()
        x = torch.randn(40, 5, 12, dtype=torch.double)
        t = torch.rand(40, 5, 1, dtype=torch.double) * 3
        out = cell(x, t)
        with pytest.raises(ValueError):
            cell(x, -t)
        assert not cell(x, torch.zeros_like(t)).any()
        if solver == "exact":
            y = cell(x.repeat_interleave(2, 1), t.repeat_interleave(2, 1) / 2)
            torch.testing.assert_close(y[:, 1::2], out, atol=2e-12, rtol=0)
        out.square().mean().backward()
        assert all(p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in cell.parameters())
        c, v, (a, w, *params) = cell.coefficients(x[:, 0])
        s = t[:, 0]

        def advance(h):
            q, p = reflect(h - c, v).chunk(2, -1)
            return h + reflect(torch.cat(f(q, p, a, w, s, *params), -1), v)

        h, g = x[:, 1], x[:, 2]
        torch.testing.assert_close(reflect(reflect(h, v), v), h, rtol=0, atol=1e-12)
        assert ((advance(h) - advance(g)).norm(dim=-1) <= (h - g).norm(dim=-1) + 1e-12).all()
        if nonlinear:
            args = tuple(
                k.detach().requires_grad_(True)
                for k in (
                    h[:1, :2],
                    g[:1, :2],
                    a[:1, :2],
                    w[:1, :2],
                    s[:1],
                    params[0][:1, :2],
                    params[1][:1, :2],
                )
            )
            assert torch.autograd.gradcheck(f, args)
