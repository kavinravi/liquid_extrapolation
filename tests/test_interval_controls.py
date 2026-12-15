import pytest
import torch

from exposure import installed
from harness import TASKS
from intervals import model, rotated


def test_full_matrix_observation():
    g = torch.Generator().manual_seed(147)
    m, a, w = torch.randn(3, 1, 6, 8, generator=g, dtype=torch.float64)
    m, rate, w = (t.clone().requires_grad_() for t in (m, a.exp(), w))
    dt = torch.rand(1, 6, 1, generator=g, dtype=torch.float64) / 4
    h, values = rotated(m, rate, w, dt)
    eye = torch.eye(8, dtype=torch.float64)
    z = torch.zeros(8, dtype=torch.float64)
    for i in range(6):
        v = w[0, i].clone()
        v[0] = 1
        R = eye - 2 * torch.outer(v, v) / v.square().sum()
        A = R @ torch.diag(rate[0, i]) @ R
        e = z - m[0, i]
        t = dt[0, i]
        final = torch.matrix_exp(-t * A) @ e
        y = m[0, i] + torch.linalg.solve(A, e - final) / t
        torch.testing.assert_close(y, values[0, i], rtol=0, atol=2e-12)
        z = m[0, i] + final
    torch.testing.assert_close(h[0], z, rtol=0, atol=2e-12)
    assert torch.autograd.gradcheck(rotated, (m, rate, w, dt), fast_mode=True)


@pytest.mark.parametrize("view", ["event", "norm", "linear", "local"])
def test_initialization_and_hold(view):
    with installed():
        task = TASKS["exposure_linear"]
        bank = task.batches(235, 4)
    x = bank["id"][0].double()
    u = bank["held"][0].double()
    vector = None
    for rule in ("diag", "pair", "feedback", "reflect"):
        torch.manual_seed(27)
        net = model(task, 12, kind=view + "_" + rule).double()
        p = torch.nn.utils.parameters_to_vector(net.parameters())
        if vector is None:
            vector = p
        assert torch.equal(p, vector)
        gap = (net(x) - net(u).view(4, 24, 4).mean(-1, keepdim=True)).abs().max()
        if view in ("linear", "local"):
            assert gap < 1e-12
        else:
            assert gap > 1e-7


@pytest.mark.parametrize("view", ["direct", "mlp"])
def test_direct_initialization(view):
    with installed():
        task = TASKS["exposure_cubic"]
    from exposure import model as original

    def params(factory, method):
        torch.manual_seed(37)
        net = factory(task, 16, kind=view + "_" + method)
        return torch.nn.utils.parameters_to_vector(net.parameters())

    assert torch.equal(params(original, "diag"), params(model, "reflect"))
