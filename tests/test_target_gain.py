from itertools import product

import numpy as np
import pytest

from scripts import target_gain as tg


@pytest.mark.parametrize("rate", [0, 0.2, 4.5])
def test_pair_moments(rate):
    n = 22
    z = np.random.default_rng(228).standard_normal((2, 3, n))
    a, b = tg.moments(z, rate)
    i, j = np.triu_indices(n, 1)
    d = np.exp(-rate * (j - i) / n)
    np.testing.assert_allclose(b, n * (z[..., i] * z[..., j]) @ d / (d @ d), atol=1e-12)
    k = n // 3
    keep = (i < k) & (k <= j) & (j < 2 * k)
    np.testing.assert_allclose(
        a, n * (z[..., i[keep]] * z[..., j[keep]]).sum(-1) / d[keep].sum(), atol=1e-12
    )


def test_profile_grid():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(3, 4, 6))
    rate = 2.3
    n = z.shape[-1]
    paths = np.array(list(product((-1, 1), repeat=n)))
    mass = 0.5 * np.prod(0.5 + 0.5 * np.exp(-rate / n) * paths[:, 1:] * paths[:, :-1], axis=1)
    out = tg.profile(z, tg.LEVELS, rate)
    for i, b in enumerate(tg.LEVELS):
        likelihood = np.prod(1 + paths * np.tanh(z[..., None, :] * np.exp(b) / np.sqrt(n)), axis=-1)
        np.testing.assert_allclose(out[:, i], np.log(likelihood @ mass), atol=1e-12)
    for v in np.linspace(-0.9, 0.9, 29):
        assert tg.peak(-((tg.LEVELS - v) ** 2)) == pytest.approx(v)
    assert tg.peak(tg.LEVELS) == 1 and tg.peak(-tg.LEVELS) == -1


def test_moment_inverse():
    q = np.array([-1.0, -0.2, 0.4, 0.8])
    w = np.array([0.1, 0.4, 0.4, 0.1])
    for n in (32, 16384):
        for b in np.linspace(-2, 2, 21):
            target = (w @ (q * np.sqrt(n) * np.tanh(np.exp(b) * q / np.sqrt(n)))) ** 2
            assert tg.invert(target, q, w, n) == pytest.approx(np.clip(b, -1, 1), abs=1e-10)
