import torch
import pytest

from contexts import COUNT, META
from harness import TASKS, runner
from harness.plan import assignment
from twins import installed, terms, NAMES


@pytest.mark.parametrize("weight", [1, 4, 16, 64])
@pytest.mark.parametrize("rotate", [False, True])
def test_expected_difference_penalty(weight, rotate):
    p = torch.randn(16, 5, 2, dtype=torch.double, requires_grad=True)
    y = torch.randn_like(p)
    actual = terms(p, y, weight=weight, rotate=rotate)
    assert actual.shape == (16, 5)
    if weight == 1:
        assert torch.equal(actual, runner.token_loss(p, y))
    e = p - y
    losses = []
    for i in range(0, 16, 2):
        a, b = e[i], e[(i - 1) % 16 if rotate else i + 1]
        losses.append(
            (((a + b) / 2) ** 2 + weight * ((a - b) / 2) ** 2) * 2 / (1 + weight)
        )
    reference = torch.stack(losses).mean()
    torch.testing.assert_close(actual.mean(), reference, rtol=1e-13, atol=1e-13)
    g, h = [torch.autograd.grad(v, p)[0] for v in (actual.mean(), reference)]
    torch.testing.assert_close(g, h, rtol=1e-13, atol=1e-13)


def test_examples_and_weights():
    old = runner.train
    with installed():
        assert runner.train is not old
        shards = [assignment(t, s, 4) for t in NAMES for s in range(75087, 75091)]
        assert [shards.count(j) for j in range(4)] == [20] * 4
        a, b = [TASKS[t].batches(75087, 6, 32) for t in NAMES[:2]]
        for name in a:
            assert all(torch.equal(u, v) for u, v in zip(a[name], b[name], strict=True))
        x, y = a["train"]
        context = x[:, 0, :META].reshape(len(x), COUNT, 4)
        assert torch.equal(x[::2, :, META:], x[1::2, :, META:])
        assert torch.equal(context[::2, :, [0, 1, 3]], context[1::2, :, [0, 1, 3]])
        assert (context[::2, :, 2] != context[1::2, :, 2]).any(1).all()
        assert (y[::2] != y[1::2]).any(1).all()
        with pytest.raises(ValueError):
            TASKS[NAMES[0]].batches(75087, 6, 4, case_seed=20075087)
    assert runner.train is old
