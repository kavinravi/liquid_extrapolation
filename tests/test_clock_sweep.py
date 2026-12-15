import pytest
import torch

from dynamics.clock import advance, coefficients, paired
from harness import get_task
from extension.paths import controls, subdivide


def test_exponential_and_derivatives():
    g = torch.Generator().manual_seed(26)
    params = torch.rand((8, 5), generator=g, dtype=torch.float64) * 2
    # Complex pair, real pair, repeated non-diagonalizable eigenvalue and zero time.
    params[:4] = torch.tensor(
        [
            [0.1, 0.4, 0.5, 0.9, 6],
            [0.1, 1.0, 0.01, 0.2, 0.87],
            [0.5, 1.5, 0.5, 0.5, 5],
            [0.7, 0.4, 0.2, 0.2, 0],
        ]
    )
    params.requires_grad_()
    d1, d2, a, b, t = params.T
    A = torch.stack((-d1, a, -b, -d2), -1).view(-1, 2, 2)
    full = torch.linalg.matrix_exp(A * t[:, None, None])
    actual = torch.stack(coefficients(d1, d2, a, b, t), -1).view(-1, 2, 2) + torch.eye(2)
    torch.testing.assert_close(actual, full, rtol=1e-11, atol=1e-12)
    weights = torch.randn(full.shape, dtype=torch.float64, generator=g)

    def derivative(tensor):
        return torch.autograd.grad((tensor * weights).sum(), params)[0]

    torch.testing.assert_close(derivative(actual), derivative(full), rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("nonlinear", [True, False])
def test_coordinate_change(nonlinear):
    g = torch.Generator().manual_seed(81)
    q, v, c, d, s, t = torch.randn((6, 7), generator=g, dtype=torch.float64)
    m = torch.randn((7, 2, 2), generator=g, dtype=torch.float64)

    def f(z):
        return torch.tanh(z) if nonlinear else z

    u = q - c + s * f(v - d)
    w = v - d + t * f(u)
    u1, w1 = (m @ torch.stack((u, w), -1).unsqueeze(-1)).squeeze(-1).T
    w1 = w1 - t * f(u1)
    u1 = u1 - s * f(w1)
    p = (m - torch.eye(2)).flatten(1).T
    q1, v1 = advance(q, v, c, d, *p, s, t, nonlinear=nonlinear)
    torch.testing.assert_close(q1, c + u1)
    torch.testing.assert_close(v1, d + w1)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("shear", ["none", "linear", "tanh"])
def test_same_command_split(shear, local):
    torch.manual_seed(99)
    net = paired(get_task("duffing"), 16, shear=shear, local=local).double()
    x = controls(4, 9, 8, 113)
    x[:, -1, -1] = 0
    x[:, 2:4, :2] = x[:, 1:2, :2]
    direct = net(x)
    fine = net(subdivide(x, 8))[:, 7::8]
    torch.testing.assert_close(fine, direct, atol=2e-12, rtol=2e-11)
    torch.testing.assert_close(direct[:, -1], direct[:, -2], rtol=0, atol=2e-15)

    def grads(z):
        return torch.autograd.grad(z.square().mean(), list(net.parameters()))

    for a, b in zip(grads(direct), grads(fine), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=2e-10)


@pytest.mark.parametrize("method", ["halves", "midpoint", "field"])
def test_solver_step(method):
    from dynamics.feedback import feedback

    task = get_task("relay")
    torch.manual_seed(202)
    net = feedback(task, 16, method=method).double()
    x = controls(3, 6, 2, 20221)
    x[:, -1, -1] = 0
    states = []
    net.cell.register_forward_hook(lambda _, inputs, output: states.append(output))
    pred = net(x)
    assert torch.equal(states[0][:, -1], states[0][:, -2])
    # The final linear projection can reduce identical rows in different orders.
    torch.testing.assert_close(pred[:, -1], pred[:, -2], rtol=0, atol=2e-15)
    if method == "halves":
        torch.manual_seed(202)
        frozen = feedback(task, 16, method="frozen").double()
        torch.testing.assert_close(pred, frozen(subdivide(x, 2))[:, 1::2], atol=1e-12, rtol=1e-11)
    # For positive d, the update must use the midpoint evaluation at the indicated base.
    u = torch.randn(2, 1, 16, dtype=torch.double)
    dt = torch.tensor([[[0.35]], [[0.91]]], dtype=torch.double)
    h = torch.zeros_like(u)
    m = net.cell.network

    def formula(coef, base, t):
        if method == "field":
            return base + t * 2 * torch.tanh(coef / 2)
        r, v = coef.chunk(2, -1)
        weight = torch.exp(-torch.log1p(r.exp()) * t)
        return weight * base + (1 - weight) * v.tanh()

    mid = formula(m(torch.cat((u, h), -1)), h, dt / 2)
    expected = formula(
        m(torch.cat((u, mid), -1)),
        mid if method == "halves" else h,
        dt / 2 if method == "halves" else dt,
    )
    torch.testing.assert_close(net.cell(u, dt), expected)
