from itertools import product

import numpy as np
import pytest
from scipy.special import expit, logsumexp

from scripts import switch_repeat_bayes as s


def test_exact_likelihood():
    n, cap = 64, 16
    cells, w, nu, c, _ = s.law(n, cap)
    rng = np.random.default_rng(47)
    x, t, y = rng.random((3, n))
    signs = rng.choice([-1, 1], cells)
    sig = s.signal(x, t, signs, w, nu, c)
    known, bump, oracle, score = s.posterior(y, *sig, cells)

    def ll(pred):
        return -0.5 * np.linalg.norm(y - pred) ** 2

    table = np.array(list(product((-1, 1), repeat=cells)))
    vals = np.array([ll(s.signal(x, t, z, w, nu, c)[1]) for z in table])
    log = logsumexp(vals)
    assert known + bump == pytest.approx(log - np.log(len(vals)) - ll(sig[0]), abs=1e-12)
    assert oracle == pytest.approx(ll(sig[1]) - ll(sig[0]), abs=1e-12)
    np.testing.assert_allclose(np.exp(vals - log) @ table, np.tanh(score), atol=1e-13)
    # With all inputs outside the bump box the hidden signs cannot affect the evidence.
    a = s.signal(x / 2, t, signs, w, nu, c)
    b = s.posterior(y, *a, cells)
    assert b[1] == 0 and b[0] == b[2] and not np.any(b[3])


@pytest.mark.parametrize("world", [0, 1])
def test_continuum_loss(world):
    params = s.law(128, 16)
    cells, w, nu, c, h = params
    z = np.arange(0, cells) / 3 - 1
    signs = np.where(z > 0, 1, -1)
    result = list(s.losses(world, signs, (0.15, -0.25, 0.4, z), params))
    # Composite midpoint on each half-wave integrates products of these profiles exactly.
    x = (np.arange(12 * cells) + 0.5) / (12 * cells)
    a, b, mask, idx, amp = s.signal(x, h * np.ones_like(x), signs, w, nu, c)
    for r in result:
        p = r["belief"]
        m = {"bayes": np.tanh(z), "signs": signs, "bit": np.tanh(z)}.get(
            r["method"], np.zeros(cells)
        )
        pred = (1 - p) * a + p * b
        pred[mask] = amp * p * m[idx]
        assert np.mean(((b if world else a) - pred) ** 2) == pytest.approx(r["full"], abs=1e-13)
        if r["method"] == "bayes":
            assert p == pytest.approx(expit(-0.1))


def test_rate_schedule():
    for n in s.COUNTS:
        for cap in s.sizes(n):
            cells, w, nu, c, h = s.law(n, cap)
            assert cells * cap == n and w / c < 1
            assert h * w * nu**2 == pytest.approx(0.48)
            assert n * cap * (w * nu) ** 4 == pytest.approx(0.6**4)
    with pytest.raises(ValueError):
        s.law(27, 2)


def test_repeated_information_bound():
    from scripts import switch_repeat_summary as summary

    grid = list(summary.designs(s.COUNTS))
    assert len(set(grid)) == len(grid) == 43
    assert min(summary.lower(n, r, k) for n, r, k in grid if k == r) > 0.747
    # Integrate the Gaussian log likelihood for a single, uniformly located reset.
    x, weights = np.polynomial.legendre.leggauss(36)
    u = (x + 1) / 2
    t = 0.5 + u / 2
    z, mass = np.polynomial.hermite.hermgauss(64)
    h = np.sqrt(6) * np.sin(np.pi * u)
    for n in (1, 8, 64):
        _, w, nu, c, _ = s.law(n, 1)
        d = (np.cos(w * t) - np.cos(w * t / c)) ** 2 + (np.sin(w * t) - c * np.sin(w * t / c)) ** 2
        v = (np.outer(h, nu * np.sin(w * t / c))) ** 2
        score = np.sqrt(2 * v[:, :, None]) * z
        cell = v / 2 - (np.logaddexp(score, -score) - np.log(2)) @ mass / np.sqrt(np.pi)
        common = n * d @ weights / 4
        # For n=1 this is exact up to quadrature. A sum of independent signs would give
        # this per-label divergence at larger budgets if cells could never coincide.
        gap = common + n * (weights @ cell @ weights) / 12
        assert np.exp(-gap) >= summary.lower(n, 1, 1)
