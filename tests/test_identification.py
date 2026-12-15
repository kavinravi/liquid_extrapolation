from itertools import product

import numpy as np
import pytest

from scripts.identify import identify, observed


def dataset(ops, short):
    out = []
    for i in range(2):
        for n in range(3) if short else [4, 5]:
            for s in product(range(3), repeat=n):
                j = i
                for a in s:
                    j = ops[a][j]
                out.append((i, bytes(s), j))
    return out


def test_identification_and_subset():
    ops = [[0, 1], [1, 0], [0, 0]]
    for assisted in (True, False):
        rows = dataset(ops, False)
        status, model, ind = identify(2, rows, assisted)
        assert status == "unique" and model == (ops, [0, 1])
        assert identify(2, [rows[i] for i in ind], assisted)[:2] == (status, model)
    assert identify(2, [(0, b"", 0)], True)[0] == "open"
    d = dataset([[1, 0], [1, 0], [0, 0]], True)
    assert identify(2, d, True)[0] == "reject"
    assert identify(2, d, False)[0] == "unique"


def test_one_color_required():
    x = np.zeros((3, 24, 6))
    with pytest.raises(ValueError):
        observed(x, np.zeros((3, 24)))
