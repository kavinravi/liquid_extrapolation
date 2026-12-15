import math
from itertools import product

import numpy as np
import pytest
import torch

import feature


@pytest.mark.parametrize("law", feature.LAWS)
def test_conditional_likelihood_and_posterior(law):
    x, sign, z, _ = feature.generate(law, 381, 16, "train")
    assert np.array_equal(x, feature.generate(law, 381, 16, "train")[0])
    assert set(np.unique(sign)) == {-1, 1}
    x = x[:, :6].astype(float)
    u, v, dt = x[..., 4:].transpose(2, 0, 1)
    a = np.sqrt(dt) * (x[..., :4] @ np.array(feature.GAINS))
    rho = 2 * a / (1 + np.hypot(1, 2 * a))

    def logp(s):
        if law == "correlation":
            return -0.5 * (u**2 - 2 * s * rho * u * v + v**2) / (1 - rho**2)
        if law == "axes":
            return -0.5 * (u**2 / (1 + s * rho) + v**2 / (1 - s * rho))
        if law == "radial":
            return -s * a - 0.5 * (u**2 + v**2) * np.exp(-s * a)
        return -np.logaddexp(0, -2 * s * a * math.sqrt(6) * u * np.sin(math.pi * v))

    np.testing.assert_allclose(
        0.5 * (logp(1) - logp(-1)), feature.increment(law, u, v, a), atol=2e-14
    )
    paths = np.array(list(product((-1, 1), repeat=x.shape[1])))
    transitions = paths[:, 1:] * paths[:, :-1]
    prob = (1 + transitions[None, :, :] * np.exp(-2 * dt[:, None, 1:])) / 2
    ll = logp(paths[:, None, :]).transpose(1, 0, 2).sum(2) + np.log(prob).sum(2)
    mass = np.exp(ll - ll.max(1, keepdims=True))
    answer = (mass @ paths[:, -1]) / mass.sum(1)
    np.testing.assert_allclose(feature.posterior(law, x)[:, -1], answer, atol=1e-13)
    assert z.shape[0] == (3 if law == "wave" else 2)


@pytest.mark.parametrize("square", [False, True])
def test_exact_centering(square):
    torch.manual_seed(1922)
    model = feature.Score(12, "stein", square).double()
    x = torch.randn(7, 2, dtype=torch.double, requires_grad=True)
    f = model.out(torch.nn.functional.silu(model.hidden(x)))
    derivative = torch.stack(
        [torch.autograd.grad(f[:, i].sum(), x, retain_graph=True)[0][:, i] for i in range(2)], 1
    )
    expected = (1 - x * x) * derivative - 2 * x * f if square else derivative - x * f
    torch.testing.assert_close(expected.sum(1), model(x).flatten(), atol=2e-15, rtol=2e-13)
    assert torch.autograd.gradcheck(model, x)
    nodes, weights = (
        np.polynomial.legendre.leggauss(52) if square else np.polynomial.hermite_e.hermegauss(52)
    )
    weights = weights / weights.sum()
    coords = torch.from_numpy(np.array(list(product(nodes, repeat=2))))
    mean = np.outer(weights, weights).flatten() @ model(coords).detach().numpy().flatten()
    assert abs(mean) < 1e-11


def test_rotational_projection():
    model = feature.Score(16, "rotated", False)
    x = torch.randn(21, 2)
    y = torch.stack((-x[:, 1], x[:, 0]), -1)
    z = sum(model(v) for v in (x, -x, y, -y))
    torch.testing.assert_close(z, torch.zeros_like(z), atol=4e-7, rtol=0)
    a, b = x.T.numpy()
    r = [feature.increment("radial", u, v, 0.5) for u, v in ((a, b), (-b, a), (-a, -b), (b, -a))]
    assert np.max(np.abs(r[0])) > 0.1
    for val in r[1:]:
        np.testing.assert_allclose(val, r[0])


def test_no_special_input_or_future():
    from harness import TASKS

    with feature.installed():
        task = TASKS["feature_wave"]
        x, _ = task.batches(911, 3)["id"]
        for table in (False, True):
            for kind in ("raw", "stein", "rotated"):
                net = feature.model(task, 8, rule="feedback", kind=kind, table=table)
                y = net(x)
                assert y.shape == (3, 16, 1)
                altered = x.clone()
                altered[:, 7:, 4:6] *= -1.0
                torch.testing.assert_close(net(altered)[:, :7], y[:, :7])
                y.sum().backward()
                assert all(
                    torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None
                )
