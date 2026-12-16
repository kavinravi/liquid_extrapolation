import numpy as np
import torch
import pytest

import curves
import velnorm as v
from harness import TASKS


def test_exact_two_dimensional_integrals():
    torch.manual_seed(136)
    freq = torch.arange(1, 8, dtype=torch.float64)
    x = torch.arange(16, dtype=torch.float64) * np.pi / 8
    xy = torch.cartesian_prod(x, x)
    W = torch.randn(3, 2, 5, 29, dtype=torch.float64)
    a, d = v.energies(W, freq)

    def evaluate(z):
        return torch.einsum("bi,pqri->bpqr", v.models.basis(z, freq), W)

    expected = evaluate(xy).square().sum((-1, -2)).mean(0)
    jac = sum(
        torch.autograd.functional.jvp(evaluate, xy, t.expand_as(xy))[1]
        .square()
        .sum((-1, -2))
        .mean(0)
        for t in torch.eye(2, dtype=torch.float64)
    )
    torch.testing.assert_close(a, expected)
    torch.testing.assert_close(d, jac)


@pytest.mark.parametrize("mode", v.MODES)
def test_same_trunk_and_controlled_outputs(mode):
    with curves.installed():
        task = TASKS["curves_circle_strong"]
        x = torch.tensor(curves.generate(190, True, 24, 4, 3))
        torch.manual_seed(67)
        a = v.models.model(task, 32, "series_liquid")
        torch.manual_seed(67)
        b = v.model(task, 32, mode + "_liquid")
        for s, t in zip(a.parameters(), b.parameters(), strict=True):
            assert torch.equal(s, t)
        with torch.no_grad():
            z = a.net.head[-1]
            z.weight.normal_(std=0.025)
            b.net.load_state_dict(a.net.state_dict())
        cross, cap, slow = v.MODES[mode]
        W = b.weights(x)
        if cross:
            assert not W[..., 0, :, 1:15].any() and not W[..., 1, :, 15:].any()
        if cap:
            assert all(val.max() <= 1.000002 for val in v.energies(W, b.freq))
        elif not cross:
            assert torch.equal(a.weights(x), W * (8 if slow else 1))
            if not slow:
                assert torch.equal(a(x), b(x))
        res = b(x).square().mean()
        res.backward()
        assert all(w.grad is not None and w.grad.isfinite().all() for w in b.parameters())
