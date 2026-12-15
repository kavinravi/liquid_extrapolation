from fractions import Fraction

import numpy as np
import pytest

from scripts.stationary import S, apply, powers, split, suffixes


def test_orbits():
    for n, m in ((8, 7), (12, 12), (16, 17)):
        assert max(map(len, suffixes(n).values())) == m


def test_true_invariant_and_drift():
    m = np.array([[S // 2, S // 2], [S // 4, 3 * S // 4]], dtype=object)
    bs, (x, y) = powers((m, m))
    assert x[0] * 3 <= S <= y[0] * 3
    for count, _, twice in bs:
        assert Fraction(twice, 2 * S) >= Fraction(1, 4) ** count
    with pytest.raises(AssertionError):
        split((x, y), (m, m))
    action = np.array([[0, S], [0, S]], dtype=object)
    chosen, delta = split((x, y), (action, action))
    assert chosen == {1} and Fraction(2, 3) - Fraction(1, 10**23) < Fraction(delta, S) <= Fraction(
        2, 3
    )


def test_signed_multiplication():
    low = np.array([[3 * S // 4, 0], [0, S // 3]], dtype=object)
    high = np.array([[S, S // 4], [2 * S // 3 + 1, S]], dtype=object)
    x, y = apply(
        (low, high), (np.array([S, -3 * S], dtype=object), np.array([2 * S, -S], dtype=object))
    )
    assert x[0] == 0 and y[0] == 2 * S and x[1] == -3 * S
    assert S <= y[1] <= S + 3
