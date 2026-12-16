from itertools import combinations_with_replacement
from math import comb

import numpy as np

from scripts.curves_guard import paired_gain


def test_ordered_disjoint_intervals_and_empty_products():
    rng = np.random.default_rng(61418)
    a = np.broadcast_to(np.eye(2), (12, 9, 2, 2)).copy()
    for t in range(len(a)):
        i = rng.integers(2, size=8)
        a[t, np.arange(8), i, 1 - i] = rng.uniform(-3, 3, size=8)
    for t, q in enumerate(paired_gain(iter(a)), 1):
        np.testing.assert_allclose(q[-1] ** 2, 4 * comb(t + 4, 4), rtol=2e-15)
        paths = {}
        for i in range(t + 1):
            product = np.eye(2)
            for j in range(i, t + 1):
                if j > i:
                    product = a[j - 1] @ product
                paths[i, j] = (product**2).sum(axis=(-2, -1))
        exact = sum(
            paths[i, j] * paths[k, l]
            for i, j, k, l in combinations_with_replacement(range(t + 1), 4)
        )
        np.testing.assert_allclose(q**2, exact, atol=0, rtol=1e-13)
        np.testing.assert_allclose(list(paired_gain(a[:t, 0]))[-1], q[0])
