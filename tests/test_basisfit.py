import numpy as np
import pytest
import torch

from basisfit import Basis, combine
from contexts import COUNT, META, installed
from harness import TASKS, evaluation


def test_ridge_matches_primal_and_has_no_cross_example_terms():
    gen = torch.Generator().manual_seed(81)
    a, b, y = (
        torch.randn(*shape, generator=gen, dtype=torch.double)
        for shape in ((2, 12, 16), (2, 7, 16), (2, 12, 1))
    )
    a[:, :, 1] = a[:, :, 0]
    p = combine(a, b, y, "ridge")
    for j in (0, 1):
        gram = a[j].T @ a[j] + 0.016 * torch.eye(16, dtype=torch.double)
        coef = np.linalg.solve(gram.numpy(), (a[j].T @ y[j]).numpy())
        np.testing.assert_allclose(p[j].numpy(), b[j].numpy() @ coef, atol=1e-10)
    assert not combine(a, b, y * 0, "ridge").any()
    bad = a.clone()
    bad[1] *= 10
    torch.testing.assert_close(combine(bad, b, y, "ridge")[0], p[0])
    with pytest.raises(ValueError):
        combine(a, b, y, "other")


def test_discrete_match():
    a = torch.ones(4, 12, 2)
    a[:, :, 0] *= -1
    b = torch.ones(4, 10, 2)
    b[:, :, 0] *= -1
    for z in (-1, 0, 1):
        torch.testing.assert_close(
            combine(a, b, a[:, :, :1] * -z, "match"), b[:, :, :1] * -z
        )


@pytest.mark.parametrize(
    "spec", ["swiglu", "liquid", "standalone_liquid", "standalone_gru"]
)
@pytest.mark.parametrize("rule", ["ridge", "match"])
def test_online_recalibration(spec, rule):
    with installed():
        task = TASKS["context_valve"]
        bank = task.batches(150, 8, 16)
        x, y = bank["train"]
        net = Basis(task, 12, spec=spec, rule=rule)
        evaluation.check_training(net, task, x)
        for k in ("longer", "equal"):
            evaluation.check_model(net, task, bank[k][0])
        p = net(x)
        (p - y).square().mean().backward()
        assert all(
            w.grad is not None and torch.isfinite(w.grad).all()
            for w in net.parameters()
        )
        hist = x[:, 0, :META].reshape(len(x), COUNT, 4)
        test = net.features(hist[..., [0, 1, 3]])
        query = net.features(x[..., META:])
        torch.testing.assert_close(
            p, combine(test, query, hist[..., 2:3], rule), atol=3e-5, rtol=1e-4
        )
        if rule == "ridge":
            other = x.clone()
            other[:, 0, 2:META:4] *= -4
            torch.testing.assert_close(net(other), p * -4)
