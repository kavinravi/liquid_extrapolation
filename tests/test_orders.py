import pytest
import torch

from aliasing import BASE
from harness import get_task
from harness.tasks import validate_bank
from latent import predict
from orders import Continuous, draw, evolve, installed, known


@pytest.mark.parametrize("rank", [1, 3, 4, 6])
def test_order_cases_and_exact_composition(rank):
    seed = 2347
    with installed():
        task = get_task(f"order{rank}_clean")
        assert known(task, 32).raw.shape[-2] == rank
        bank = task.batches(seed, 17, 256)
        noisy = get_task(f"order{rank}_noise").batches(seed, 17, 256)
        validate_bank(task, bank)
        for k, (x, y) in bank.items():
            assert torch.equal(x, noisy[k][0])
            if k == "train":
                assert 0.0095 < (y - noisy[k][1]).std().item() < 0.0105
            else:
                assert torch.equal(y, noisy[k][1])
    g, c = draw(rank, seed)
    assert torch.all(torch.linalg.eigvalsh(g + g.mT) < 0)
    eye = torch.eye(rank + 1, dtype=torch.double)
    w = eye.repeat(2, 2, 1, 1)
    for t, d in enumerate([31, 33]):
        a = torch.matrix_exp(g * (d / 32))
        w[t, :, :rank, :rank] = a
        w[t, :, :rank, -1] = c - (a @ c.unsqueeze(-1)).squeeze(-1)
    if rank > 1:
        a, b = w[0, :, :rank, :rank]
        assert not torch.allclose(a @ b, b @ a)
    for k, (x, y) in bank.items():
        torch.testing.assert_close(predict(w, x), y.double(), atol=3e-7, rtol=0)


def test_dissipative_control_and_gradients():
    with installed():
        task = get_task("order4_clean")
        x = task.batches(4283, 8)["mixed"][0].double()
    net = Continuous(task, 32).double()
    g, c = net.parameters_of_flow()
    assert torch.linalg.eigvalsh(g + g.mT).max() < 1e-10
    refined = x.repeat_interleave(2, 1)
    refined[..., 2] *= 0.5
    torch.testing.assert_close(net(x), net(refined)[:, 1::2], atol=1e-10, rtol=1e-9)
    net(x).square().mean().backward()
    assert all(p.grad.abs().sum() > 0 and p.grad.isfinite().all() for p in net.parameters())
    x[..., 2] = -BASE
    with pytest.raises(ValueError):
        evolve(g, c, x)
