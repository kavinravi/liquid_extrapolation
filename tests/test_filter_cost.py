import math

import numpy as np
import pytest
import torch

from scripts.bridge_constant import decode, design
from scripts.filter_cost import LAWS, methods, prediction, reference


@pytest.mark.parametrize("n", (16, 256, 1024))
def test_exact_tree_and_derivatives(n):
    rng = np.random.default_rng(395)
    x = rng.normal(size=(n, 8))
    sign = rng.choice((-1, 1), 8)
    for k, q in LAWS:
        ref = reference(x, k, math.sqrt(q), sign)
        for mode in ("serial", "tree", "plain"):
            x_t = torch.tensor(x.T, requires_grad=True)
            params = torch.tensor(
                [math.log(k), 0.5 * math.log(q)], dtype=torch.double, requires_grad=True
            )
            out = prediction(x_t, params, mode, 1)
            ((out - torch.tensor(sign)) ** 2).mean().backward()
            for v, w in ((out, ref["out"]), (x_t.grad, ref["gx"]), (params.grad, ref["params"])):
                np.testing.assert_allclose(v.detach().numpy(), w, rtol=1e-8, atol=2e-12)


def test_approximate_recurrences():
    x = torch.randn(4, 256, generator=torch.Generator().manual_seed(29), dtype=torch.double)
    k, q = 2, 8
    params = torch.tensor([math.log(k), 0.5 * math.log(q)], dtype=x.dtype, requires_grad=True)
    for mode, b in methods(256, q, "f64"):
        if mode in ("tree", "plain", "serial"):
            continue
        out = prediction(x, params, mode, b)
        if mode in ("sums", "quadratic"):
            m = 256 // b
            expected = decode(x.T.numpy(), k, q, m, design(256, k, q, m))
            y = expected["original" if mode == "sums" else "adjusted"]
        else:
            h = 0.0
            for w in (x * math.sqrt(q / 256)).T:
                h = math.exp(-k / 256) * h
                h = h + w if mode == "linear" else h * (1 - w.tanh().abs()) + w.tanh()
            y = h.tanh() if mode == "linear" else h
        np.testing.assert_allclose(out.detach(), y, atol=1e-13)
        assert torch.autograd.gradcheck(lambda v: prediction(x, v, mode, b), (params,))
    with pytest.raises(ValueError):
        prediction(x[:, :120], params, "tree", 1)
