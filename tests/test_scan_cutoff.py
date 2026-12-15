from math import comb

import numpy as np
import pytest

from scripts.scan_cutoff import coefficients, direct, needed, REAL, solve


@pytest.mark.parametrize("n", (13, 25, 49, 97, 193))
def test_counts(n):
    exact = [0] * n
    for j in range(2, n + 1, 6):
        for length in (n - j, n - j - 1):
            for q in range(length % 2, length + 1, 2):
                exact[q] += comb((q + length) // 2, q)
    np.testing.assert_allclose(coefficients(n), np.array(exact, dtype=REAL), rtol=1.0e-16, atol=0)


@pytest.mark.parametrize("n", (13, 25, 49))
@pytest.mark.parametrize("lam", (0.0, 0.5, 1.0))
def test_direct(n, lam):
    if np.finfo(REAL).nmant < 63:
        pytest.skip("extended real required")
    e, phase, r, val, path, norm = solve(n, lam)
    reference = np.array(direct(n, lam, n + 1), dtype=REAL)
    np.testing.assert_allclose(reference[:-1], val, rtol=1.0e-13, atol=0.0)
    assert abs(reference[-1] - val[-1]) < 1.0e-13
    assert norm < 1.0e-14
    assert needed(abs(val - val[-1]), 0.01) <= n
    assert max(abs(path[:, 0] + path[:, 1] + path[:, 4] ** 2 + path[:, 5] ** 2)) < 1.0e-14 * e**2


def test_last_crossing():
    assert needed(np.array([1.0, 0.1, 0.01, 0.02, 0]), 0.02) == 5
    assert needed(np.array([0.01, 0]), 0.02) == 1
    with pytest.raises(ValueError):
        solve(12, 0.5)
