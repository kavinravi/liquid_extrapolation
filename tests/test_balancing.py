import itertools
import math

import numpy as np
import pytest
import torch

from scripts.balancing import balanced, error, gramians, project
from transport import compose


def test_balancing_matches_words_and_fixed_similarity():
    rng = np.random.default_rng(863)
    w = np.tile(np.eye(4), (2, 2, 1, 1))
    w[..., :3, :] = rng.normal(size=(2, 2, 3, 4)) * 0.23
    c = np.array([1.0, 0.0, 0.0])
    p, q = gramians(w, c, 3)
    a = w.reshape(4, 4, 4)[:, :3, :3]
    b = w.reshape(4, 4, 4)[:, :3, 3]
    check_p, check_q = np.zeros_like(p), np.zeros_like(q)
    for n in range(3):
        for word in itertools.product(range(4), repeat=n):
            m = np.eye(3)
            for i in word:
                m = a[i] @ m
            check_q += np.outer(c @ m, c @ m) / 4**n
            for v in b:
                check_p += np.outer(m @ v, m @ v) / 4 ** (n + 1)
    np.testing.assert_allclose(check_p, p)
    np.testing.assert_allclose(check_q, q)
    s = balanced(w, c)
    reduced, read = project(w, c, s, 2)
    basis = np.eye(4)
    basis[:3, :3] = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    v = np.linalg.inv(basis) @ w @ basis
    d = c @ basis[:3, :3]
    factors = balanced(v, d)
    np.testing.assert_allclose(factors[0], s[0])
    other, head = project(v, d, factors, 2)
    for i, j in itertools.product(range(4), repeat=2):

        def impulse(m, k):
            f = m.reshape(4, 3, 3)
            return k @ f[j, :2, :2] @ f[i, :2, -1]

        assert abs(impulse(other, head) - impulse(reduced, read)) < 1e-12
    assert error(np.array([np.inf])) is None
    assert error(np.array([1e289, -1e289])) == 1e289
    with pytest.raises(ValueError):
        project(w, c, s, 4)


def test_small_commuting_nuisance_gives_large_signed_error():
    # Keep the forward-then-invert computation exactly representable in float64.
    for q in (0.5, 0.25, 0.125):
        w = torch.eye(2, dtype=torch.double).repeat(2, 2, 1, 1)
        for a, r in zip(w, (q, q * q), strict=True):
            a[:, 0, 0], a[:, 0, 1] = r, q * (1 - r)
        torch.testing.assert_close(w[0] @ w[1], w[1] @ w[0])
        for order in ("balanced", "forward", "inverse"):
            y = compose(w, 48, order)[0, 0, 1]
            assert math.isclose(y.item(), q * (1 - q**-5), rel_tol=1e-11)


def test_exact_hidden_counterexample_on_all_short_words():
    a, b = math.pi / 31, math.pi / 33
    omega = np.array([a + b, a - b])
    for q in (0.91, 0.83, 0.76):
        amplitude = q**-55

        def step(z, u, t):
            return amplitude * u + (z - amplitude * u) * q**t * np.exp(1j * omega * t)

        def read(z):
            return float((z[1] - z[0]).real)

        expected = -2 * math.sin(48 * a) * math.sin(48 * b) * q**-7
        assert math.isclose(read(step(0.0, 1.0, 48)), expected, rel_tol=1e-9)
        for seq in itertools.product(itertools.product((-1.0, 1.0), (31, 33)), repeat=4):
            z = 0.0
            for u, t in seq:
                z = step(z, u, t)
                assert abs(read(z)) <= 4 * q**9 / (1 - q**31)
