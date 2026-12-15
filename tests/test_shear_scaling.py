from itertools import product
from math import log, hypot
import numpy as np

from scripts.shear_scaling import frequencies, bounds, uniform
from shears import commands, frequency


def test_enumeration_and_probability():
    fib = [0, 1]
    for _ in range(13):
        fib.append(fib[-1] + fib[-2])
    for m in range(1, 13):
        words = list(product((0, 1), repeat=m))
        k = [frequency(w) for w in words]
        assert all(commands(*pair) == word for word, pair in zip(words, k, strict=True))
        assert max(k) == (fib[m + 2], fib[m + 1])
        np.testing.assert_allclose(sum(1 / (p * q) for p, q in k), 1, atol=1e-13, rtol=0)
        _, pair, norm, qnorm = next(frequencies(np.array(words)[:, ::-1], {m}))
        np.testing.assert_allclose(np.exp(pair), k, rtol=1e-13)
        np.testing.assert_allclose(np.exp(norm), np.linalg.norm(k, axis=-1), rtol=1e-13)
        np.testing.assert_allclose(
            np.exp(qnorm), np.linalg.norm(np.array(k) - 1, axis=-1), rtol=1e-13
        )


def test_long_and_single_word_bounds():
    x = np.random.default_rng(333).integers(2, size=(2, 16384), dtype=np.uint8)
    m, pair, norm, qnorm = next(frequencies(x, {16384}))
    for j, row in enumerate(x):
        p, q = frequency(row[::-1].tolist())
        np.testing.assert_allclose(pair[j], [log(p), log(q)], atol=2e-10, rtol=0)
        np.testing.assert_allclose(norm[j], log(p * p + q * q) / 2, atol=2e-10, rtol=0)
        np.testing.assert_allclose(
            qnorm[j], log((p - 1) ** 2 + (q - 1) ** 2) / 2, atol=2e-10, rtol=0
        )
    lo, hi = bounds(qnorm, m)
    assert ((hi < 1e-5) & (hi >= lo)).all()
    lo, hi = bounds(qnorm, 64)
    assert ((hi == 0.5) & (lo == hi)).all()


def test_exact_bin_variance_and_finite_lower():
    x, weights = np.polynomial.legendre.leggauss(32)
    phases = (x + 1) * (np.pi / 4)
    for p, q in [(1, 2), (4, 5), (7, 1)]:
        vals = [weights @ np.exp(1j * j * phases) / 2 for j in (p, q)]
        actual = uniform(np.log([[p, q]]), 2)[0]
        assert abs(actual - (1 - abs(vals[0] * vals[1]) ** 2) / 2) < 1e-14
    lo, hi = bounds(np.array([log(hypot(2, 1))]), 1)
    assert abs(lo[0] - 0.5 * 5 / (5 + 8 * 13 * 4)) < 1e-14
    assert lo[0] < hi[0]
