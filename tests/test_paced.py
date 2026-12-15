import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from paced import Paced, duration


@pytest.mark.parametrize("square", [True, False])
def test_differential_solution(square):
    torch.manual_seed(871)
    net = Paced(2, square=square).double()
    x = torch.randn(1, 11, 2, dtype=torch.double)
    dt = torch.tensor([0, 0.5, 1e-10, 0.01, 3, 1, 0, 9, 1, 2, 4], dtype=torch.double)[None, :, None]
    with torch.no_grad():
        pred = net(x, dt)[0].numpy()
        params = net.map(x)[0].numpy()
    state = np.zeros(3)
    for out, theta, t in zip(pred, params, dt[0, :, 0].numpy(), strict=True):
        r, u, g, cq, cv, p, q, a, b = theta
        d1, d2, A, B = 2 / (1 + np.exp([2 - p, 2 - q, 1 - a, 1 - b]))
        rate = np.logaddexp(0, r)
        u, g, cq, cv = np.tanh([u, g, cq, cv])

        def rhs(_, z):
            s, h, v = z
            speed = 1 + g * (s * s if square else s)
            return [
                rate * (u - s),
                speed * (-d1 * (h - cq) + A * (v - cv)),
                speed * (-B * (h - cq) - d2 * (v - cv)),
            ]

        if t:
            ref = solve_ivp(rhs, (0, t), state, rtol=1e-12, atol=1e-14, method="DOP853")
            assert ref.success
            state = ref.y[:, -1]
        np.testing.assert_allclose(out, state[1:], atol=3e-12, rtol=2e-11)


@pytest.mark.parametrize("square", [True, False])
@pytest.mark.parametrize("rule", ["integral", "local", "end"])
def test_paced_gradient_and_clock(square, rule):
    torch.manual_seed(231)
    net = Paced(16, square=square, rule=rule).double()
    x = torch.randn(3, 7, 16, dtype=torch.double, requires_grad=True)
    dt = torch.rand(3, 7, 1, dtype=torch.double, requires_grad=True) * 5
    original = net(x, dt)
    parts = dt.repeat_interleave(3, 1) * dt.new_tensor([0.13, 0.2, 0.67]).repeat(7)[None, :, None]
    fine = net(x.repeat_interleave(3, 1), parts)[:, 2::3]
    if rule == "end":
        assert (fine - original).abs().max() > 1e-5
        return
    torch.testing.assert_close(original, fine, atol=1e-11, rtol=1e-10)

    def grads(y):
        return torch.autograd.grad(y.square().sum(), [x, dt, *net.parameters()], retain_graph=True)

    for a, b in zip(grads(original), grads(fine), strict=True):
        torch.testing.assert_close(a, b, atol=3e-10, rtol=3e-9)
    assert not net(x, torch.zeros_like(dt)).count_nonzero()


def test_small_time_variance():
    t = torch.logspace(-11, 1, 100, dtype=torch.double)[None, :, None]
    a = torch.ones_like(t)
    u = torch.ones_like(t)
    u[:, 1::2] *= -1
    g = a
    v = duration(a, u, g, t, square=True, rule="integral")
    assert torch.all(t <= v) and torch.all(v <= 2 * t)
