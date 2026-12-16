"""Oracle loss for a bit sent before a uniform question on a sign-symmetric record."""

from functools import lru_cache
from itertools import product

import numpy as np


@lru_cache
def patterns(size):
    return np.column_stack(
        (np.ones(2 ** (size - 1)), list(product((-1, 1), repeat=size - 1)))
    )


def minimum(values, *, mistakes):
    """Rows have equal mass within a public condition. Opposite signs are implicit."""
    y = np.asarray(values, dtype=float)
    if (
        y.ndim != 2
        or not len(y)
        or not 1 <= y.shape[1] <= 10
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected finite observations of one to ten binary targets")
    v = np.sign(y) if mistakes else y
    total = y.size if mistakes else np.abs(y).sum()
    codes = patterns(y.shape[1])
    benefit = np.abs(v @ codes.T).sum(0)
    idx = int(benefit.argmax())
    return max(0.0, float(total - benefit[idx])) / (2 * y.size), codes[idx].copy()
