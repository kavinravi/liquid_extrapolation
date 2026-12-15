from decimal import Decimal, localcontext

import numpy as np
import pytest
import torch

from extension.composition import model
from verification.cover import advance_labels, verify
from verification.encoder import EPS_HI, EPS_LO, S, logistic
from verification.real import D, EYE, NOISE, Enclosure, operator, sigmoid


def test_nonlinearity_intervals():
    with localcontext() as ctx:
        ctx.prec = 85
        for eps in (Decimal(1) / 100000, Decimal.from_float(1e-5)):
            assert EPS_LO <= eps * S * S <= EPS_HI
        for x in (*range(-70, 71), -0.0001, 1.318, 0.659, 0.123456, -3.14159):
            a = int(x * S)
            low, high = logistic(a)
            value = 1 / (1 + (-Decimal(a) / S).exp())
            assert 0 <= low <= value * S <= high <= S
            assert abs(float(value) - sigmoid(np.array([float(x)]))[0]) < 1e-13


def test_jacobian_and_ellipsoidal_remainder():
    torch.manual_seed(955)
    net = model("point_cfc", dict(task="permutation", width=64))
    enc = Enclosure({k: t.numpy() for k, t in net.state_dict().items()})
    net.double()
    z = net.embed(torch.eye(8, dtype=torch.double))
    z = z + net.first(z)
    np.testing.assert_allclose(z.detach().numpy(), enc.z, atol=1e-13, rtol=0)
    token = net.norm(z)[6]

    def direct(h):
        raw = net.cell.backbone(torch.cat((token, h)))
        p, q, a, b = net.cell.heads(torch.nn.functional.silu(raw)).chunk(4)
        gate = torch.sigmoid(0.24 * a + b)
        return (1 - gate) * p.tanh() + gate * q.tanh()

    rng = np.random.default_rng(942)
    h = rng.uniform(-1, 1, (1, D))
    symbol = np.array([6])
    y, j, details = enc.linearize(h, symbol)
    h0 = torch.from_numpy(h[0])
    np.testing.assert_allclose(y[0], direct(h0).detach().numpy(), rtol=0, atol=1e-13)
    jac = torch.autograd.functional.jacobian(direct, h0)
    np.testing.assert_allclose(j[0], jac.numpy(), rtol=0, atol=1e-13)
    a = rng.normal(size=(D, D)) / 12
    gram = a @ a.T
    assert operator(gram) >= np.linalg.eigvalsh(gram)[-1]
    R = 0.018
    r = R * np.sqrt(operator(gram))[None]
    next_y, shape, new_r = enc.advance(h, symbol, gram[None], R, r)
    assert 0 < np.linalg.eigvalsh(shape[0])[0]
    assert R * np.sqrt(np.linalg.eigvalsh(shape[0])[-1]) <= new_r[0]

    def unit():
        u = rng.normal(size=(96, D))
        return u / np.linalg.norm(u, axis=1, keepdims=True)

    change = R * (unit() @ a.T)
    actual = enc.linearize(h + change, np.full(len(change), 6))[0]
    remainder = enc.remainder(details, gram[None], R, r)[0]
    assert np.linalg.norm(actual - y - change @ j[0].T, axis=1).max() <= remainder - NOISE
    delta = (actual - next_y + NOISE * unit()) / R
    assert np.max((delta * np.linalg.solve(shape[0], delta.T).T).sum(1)) < 1


class ExactAction:
    n = 4

    def linearize(self, h, symbols):
        return (EYE[symbols],)

    def advance(self, x, symbols, p, R, r):
        y = advance_labels(x.argmax(1), symbols - self.n, self.n)
        return EYE[y], np.broadcast_to(EYE * 0.25, p.shape), np.full(len(x), R * 0.6)

    def margin(self, x, symbols, labels, r):
        return 1 - (x.argmax(1) != labels).astype(float) - r


def test_universal_induction_rejects_bad_initialization_and_edges():
    enc = ExactAction()
    cover = dict(centers=EYE[:4], labels=np.arange(4), radius=0.018)
    result = verify(enc, cover, check_shapes=True)
    assert result["checked"] == 16 and result["leaves"] == 12
    with pytest.raises(AssertionError, match="initial"):
        verify(enc, cover | dict(labels=np.roll(cover["labels"], 1)))
    enc.advance = lambda x, symbols, p, R, r: (x, p * 0.25, r * 0.6)
    with pytest.raises(AssertionError, match="separation"):
        verify(enc, cover)
