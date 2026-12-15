from fractions import Fraction
from itertools import product

import pytest

from scripts.ratio_certificate import extreme, search, verify, wrong_gap


@pytest.mark.parametrize("upper", [False, True])
def test_extreme_matches_vertices(upper):
    lo, hi = [32, 1, 0, 5], [32, 8, 13, 8]
    num, den = [1, 2, 4, 5], [2, 7, 1, 4]
    order = sorted(range(4), key=lambda i: Fraction(num[i], den[i]), reverse=upper)
    a, b = extreme(lo, hi, (num, den, order), upper)

    def ratio(v):
        return Fraction(
            sum(x * y for x, y in zip(v, num, strict=True)),
            sum(x * y for x, y in zip(v, den, strict=True)),
        )

    assert Fraction(a, b) == (max if upper else min)(
        ratio(x) for x in product(*zip(lo, hi, strict=True))
    )


def test_certificate_and_corruption():
    w = [[[0, 1], [1, 0]]]
    b = [[1, 0], [0, 1]]
    law, y = [[1, 0]], [0, 1]
    proof = search(w, law, 2, 0.1)
    assert verify(w, b, law, y, 2, proof) > 0
    proof["hi"][1][0] = 0
    with pytest.raises(AssertionError):
        verify(w, b, law, y, 2, proof)
    proof = search(w, law, 2, 0.1)
    proof["edges"][0][1] = 1
    with pytest.raises(AssertionError):
        verify(w, b, law, y, 2, proof)


@pytest.mark.parametrize("q", [1, 2, 4, None])
def test_recurrence_failure(q):
    w = [[[0.125, 0.875], [0, 1]]]
    b = [[0.25, -0.5], [-0.5, 0.5]]
    law, y = [[0, 1]], [0, 1]
    assert wrong_gap(w, b, [0, 0, 0], law, y, q) > 0
    assert wrong_gap(w, b, [1, 0, 0], law, y, q) < 0
