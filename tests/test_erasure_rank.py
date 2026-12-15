from itertools import product

import numpy as np
import pytest

from research.evaluate import machine
from scripts.erasure_rank import check_universal, lift, universal, verify, witness


def test_concatenated_words_force_diagonal():
    table, colors = (a.tolist() for a in machine("erase12"))
    p = witness(table, colors, 4)
    assert (p["images"], p["targets"], p["matched"]) == (475, 608, 60)
    assert len(p["prefixes"]) == 20
    verify(table, colors, p)
    p["prefixes"][0] = p["prefixes"][1]
    with pytest.raises(AssertionError):
        verify(table, colors, p)


def test_independent_integer_execution():
    check_universal(4)
    f, y = universal(4)
    p, denom, d = lift(f, y)
    mat = p.astype(object)
    for word in product(range(3), repeat=5):
        a = np.eye(5, dtype=object)
        expected = list(range(4))
        for i in word:
            a = a @ mat[i]
            expected = [f[i][j] for j in expected]
        assert (a.sum(1) == denom**5).all()
        assert (a @ d)[:4].tolist() == [5**5 * (2 * y[j] - 1) for j in expected]
