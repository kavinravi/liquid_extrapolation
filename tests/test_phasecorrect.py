import numpy as np
import pytest
import torch

from exchange import samples
from interference import HALF, simulate
from phasecorrect import nominal, predict, prefix


def scalar(x, rate):
    theta = x[0, :2].copy() * HALF
    u = v = 0j
    p = np.zeros(2)
    a = np.zeros(2)
    q = np.array([0.0, 0.0, -1.0])
    last = prior = 0
    for row, coef in zip(x, rate, strict=True):
        i = int(row[3])
        j = 1 - i
        e = np.cos(HALF * row[5])
        z = np.exp(2j * theta.sum())
        second = -HALF * ((0.5 + coef[0]) * p[j] + coef[1] * q[j] - coef[2] * last * (i != prior))
        a[i] += a[j] - (z.conjugate() * (e * (u + v) + second * u)).imag
        theta[i] += theta[j]
        p[i] -= e * e + 2 * e * (u / z).real
        u += e * z
        v += second * z
        last, prior = e**2, i
        step = last * (q[2] - q[i])
        q[i] += step
        q[2] -= step
        yield [
            1.0,
            u.real,
            u.imag,
            *p,
            v.real,
            v.imag,
            *a,
            u.real**2,
            u.real * u.imag,
            u.imag**2,
            p[0] * u.real,
            p[0] * u.imag,
            p[1] * u.real,
            p[1] * u.imag,
        ]


@pytest.mark.parametrize("n", (1, 2, 3, 6, 9, 16))
def test_associative_equations(n):
    rng = np.random.default_rng(n)
    x = samples(rng, 12, n, 0.12, 0.5).astype(float)
    x[:, 0, :2] /= HALF
    rate = rng.uniform(-1, 1, (*x.shape[:2], 3))
    y, path = predict(torch.tensor(x), torch.tensor(rate))
    ref = np.array([list(scalar(a, b)) for a, b in zip(x, rate, strict=True)])
    np.testing.assert_allclose(path.numpy(), ref, atol=2.0e-10, rtol=2.0e-11)
    assert y.abs().max() <= 1
    if n > 1:
        s, _ = predict(torch.tensor(x[:, :-1]), torch.tensor(rate[:, :-1]))
        torch.testing.assert_close(s, y[:, :-1], rtol=0, atol=1.0e-12)


def test_rate_gradients():
    rng = np.random.default_rng(38)
    x = torch.tensor(samples(rng, 2, 5, 0.12, 0.2), dtype=torch.float64)
    rate = torch.tensor(rng.uniform(-0.6, 0.6, (2, 5, 3)), requires_grad=True)
    assert torch.autograd.gradcheck(lambda r: predict(x, r)[0], (rate,))
    with pytest.raises(ValueError):
        predict(x, rate[:, :4])
    x[:, 0, 4] = 0.5
    with pytest.raises(ValueError):
        predict(x, rate)


def test_order_and_exact_powers():
    rng = np.random.default_rng(185)
    beta = np.array([0.4, -0.3, 0.5])
    x = samples(rng, 64, 9, 0.04, 0.08).astype(float)
    x[:, 0, :2] /= HALF
    e = np.cos(x[..., 5] * HALF)
    rate = torch.tensor(beta).expand(*x.shape[:2], 3)
    errors = []
    for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
        x[..., 5] = np.arccos(e * scale) / HALF
        ref, terms, _ = simulate(x, (beta, 0))
        a = torch.from_numpy(x)
        _, _, q = nominal(a[..., 3], torch.from_numpy(e * scale), a[:, 0, :2])
        np.testing.assert_allclose(q.numpy(), terms[..., 1], rtol=0, atol=1.0e-15)
        y, _ = predict(a, rate)
        errors.append(np.mean((ref - y.numpy()) ** 2) ** 0.5)
    assert 15 < errors[-2] / errors[-1] < 17


def test_composition_order():
    rng = np.random.default_rng(7159)
    a = torch.tensor(rng.uniform(-1.0, 1.0, (2, 19, 4, 4)))
    b = prefix(a)
    m = torch.eye(4, dtype=a.dtype)
    for i in range(a.shape[1]):
        m = a[:, i] @ m
        torch.testing.assert_close(b[:, i], m)
