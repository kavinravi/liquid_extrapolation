from itertools import product
from math import ceil

import numpy as np
import pytest

from scripts.switch_cover import counts, depth, witnesses
from scripts.switch_orders import contains, reduced


@pytest.mark.parametrize("q,n", [(2, 5), (3, 3), (3, 4), (4, 2)])
def test_periodic_cover(q, n):
    alphabet = "ABCD"[:q]
    short = list(reduced(alphabet, n))
    m = (q * n + 1) // 2
    left = (alphabet * n)[:m]
    right = (alphabet[::-1] * n)[:m]
    assert all(contains(left, w) or contains(right, w) for w in short)
    assert 2 * sum(counts(q, n, True)[:m]) < len(short)
    for limit in (m - 1, m):
        for mask, words in ((True, short), (False, list(product(alphabet, repeat=n)))):
            best = max(sum(contains(o, w) for w in words) for o in product(alphabet, repeat=limit))
            assert best == sum(counts(q, n, mask)[: limit + 1])


def test_batches_cover_required_depth():
    for q, k, r in product(range(2, 8), (10, 53, 120, 1000), range(1, 12)):
        cap = ceil((k + q / 2) / (1 - (1 - 2 / q) ** r))
        assert cap - depth(q, cap, r) >= k
        for _ in range(r):
            j = cap * 2 // q
            assert (j * q + 1) // 2 <= cap
            cap -= j


def test_all_fixed_clock_pairs():
    rows = list(witnesses())
    assert len(rows) == 108 and all(r["visible"] == 1 for r in rows)
    assert sum(r["attempts"] for r in rows) == 7290
    assert np.min([r["gap"] for r in rows]) > 2e-5
