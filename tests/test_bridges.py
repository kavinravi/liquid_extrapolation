import itertools

import numpy as np
import pytest
import torch

from scripts.bridges import exact, weights, updates, diagnosis, directions


@pytest.mark.parametrize("k,q", [(0, 1), (1, 1), (4, 4), (2, 8), (8, 2)])
def test_path_sum_and_matrix(k, q):
    n = 8
    x = np.random.default_rng(23).normal(size=(n, 5))
    y, d = exact(x, k, q)
    a, b = np.exp(-k / n), np.sqrt(q / n)
    paths = np.array(list(itertools.product([-1, 1], repeat=n)))
    w = (1 + a * paths[:, 1:] * paths[:, :-1]).prod(1)[:, None] * np.exp(b * paths @ x)
    np.testing.assert_allclose(y, paths[:, -1] @ w / w.sum(0), atol=1e-14, rtol=1e-13)
    if k:
        h = 1e-5
        finite = (exact(x, k + h, q)[0] - exact(x, k - h, q)[0]) / (2 * h)
        np.testing.assert_allclose(d, finite, atol=1e-10, rtol=1e-7)
    for m in (1, 2, 4, 8):
        left, right, c = weights(n, k, q, m, False)
        for i, block in enumerate(x.T.reshape(len(y), m, n // m)):
            p = np.array([0.5, 0.5])
            for row in block:
                t = np.array(
                    [
                        [
                            0.5
                            * (1 + np.exp(-k / m) * s * r)
                            * np.exp(-0.5 * ((row - left * s - right * r) ** 2).sum())
                            for r in (-1, 1)
                        ]
                        for s in (-1, 1)
                    ]
                )
                p = p @ t
            np.testing.assert_allclose(
                updates(x, k, q, m)[0, i], np.diff(p)[0] / p.sum(), atol=1e-13
            )
        if k == 0 or m == n:
            np.testing.assert_allclose(
                updates(x, k, q, m), np.broadcast_to(y, (4, len(y))), atol=1e-13
            )
        if k and m < n:
            assert c > 0 and np.max(abs(updates(x, k, q, m)[0] - updates(x, k, q, m)[1])) > 1e-5


def test_hessian():
    n, m = 1024, 64
    x = np.random.default_rng(81).normal(size=(n, 1))
    data = {}
    diagnosis(x, 1, 1, data)
    a = np.exp(-1 / n)

    def fn(z):
        h = torch.zeros((), dtype=z.dtype)
        for y in z:
            h = (a * h + torch.tanh(y / np.sqrt(n))) / (1 + a * h * torch.tanh(y / np.sqrt(n)))
        return h

    t = torch.tensor(x[:, 0], requires_grad=True)
    g = torch.autograd.grad(fn(t), t, create_graph=True)[0]
    np.testing.assert_allclose(g.detach().numpy(), data["gradient"][:, 0], rtol=1e-12, atol=1e-13)
    v = torch.from_numpy(directions(m))
    hessian = []
    for vj in v.T:
        h = torch.autograd.grad(g[-m:] @ vj, t, retain_graph=True)[0]
        hessian.append((h[-m:] @ v).numpy() * n * n)
    np.testing.assert_allclose(data["hessian_64"][0], np.stack(hessian), rtol=1e-9, atol=1e-10)


def test_block_weights_from_conditional_means():
    n, k, q = 32, 4, 2
    a = np.exp(-k / n)
    lft, rgt, _ = weights(n, k, q, 4, False)
    for s, r in itertools.product([-1, 1], repeat=2):
        mean = [(a**i * s + a ** (8 - i) * r) / (1 + a**8 * s * r) for i in range(1, 9)]
        np.testing.assert_allclose(lft * s + rgt * r, np.array(mean) * np.sqrt(q / n), atol=1e-13)
    with pytest.raises(ValueError, match="equal"):
        weights(n, k, q, 6, False)
