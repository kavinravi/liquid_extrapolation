import pytest
import torch

from aliasing import installed
from harness import get_task
from transport import Transport, compose, powers, schedule


def test_signed_solutions():
    for k in range(400):
        a, b = powers(k)
        assert 31 * a + 33 * b == k
        assert abs(a) + abs(b) == min(abs(a + i * 33) + abs(b - i * 31) for i in range(-8, 9))
        path = schedule(k)
        assert sum(path) == k and len(path) == abs(a) + abs(b)
        assert all(0 <= sum(path[:j]) <= max(k, 63) for j in range(len(path) + 1))
    with pytest.raises(ValueError):
        powers(-1)
    assert powers(48) == (9, -7)
    assert powers(64) == (1, 1)


def test_affine_semigroup():
    torch.manual_seed(43)
    field = 0.1 * torch.randn(2, 4, 4, dtype=torch.double)
    field[:, 2:] = 0
    w = torch.stack([torch.matrix_exp(field * t / 32) for t in (31, 33)])
    for k in [0, 1, 17, 31, 33, 36, 48, 64, 107]:
        for order in ("balanced", "forward", "inverse"):
            torch.testing.assert_close(compose(w, k, order), torch.matrix_exp(field * k / 32))


@pytest.mark.parametrize("nonlinear", [False, True])
def test_latent_inverse_and_time(nonlinear):
    with installed():
        task = get_task("clock_high")
        x = task.batches(92, 6)["id"][0].double()
        net = Transport(task, 12, nonlinear=nonlinear).double()
    with torch.no_grad():
        net.raw.normal_(0, 0.01)
    a, b = x[..., :2], x[..., 2:4]
    torch.testing.assert_close(net.coordinates(net.coordinates(a, b), b, True), a)
    out = net(x)
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    joined = x.clone()
    joined[..., -1] = 0
    torch.testing.assert_close(net(joined), a)
    joined[..., -1] = task.dt_scale * 2
    step = x.clone()
    step[..., -1] = task.dt_scale * 31 / 32
    first = net(step)
    step[..., :2] = first.detach()
    step[..., -1] = task.dt_scale * 33 / 32
    torch.testing.assert_close(net(step), net(joined))
    joined[0, 1, -1] += 1 / 256
    with pytest.raises(ValueError, match="grid"):
        net(joined)


def test_low_and_high_affine_fit():
    from scripts.transport_scores import fit_steps, path

    with installed():
        for which in ("low", "high"):
            bank = get_task("clock_" + which).batches(62, 7, 96)
            maps = fit_steps(*bank["train"])
            for k, key in [(36, "near"), (48, "half"), (64, "double")]:
                x, y = bank[f"{key}_{which}"]
                x[:, 1:, :2] = torch.nan
                pred = path(maps, x, k, "balanced")
                torch.testing.assert_close(torch.tensor(pred), y.double(), atol=3e-6, rtol=0)
            with pytest.raises(ValueError, match="rank"):
                fit_steps(torch.zeros_like(x), y)
