"""Cumulative gain of two ordered, disjoint intervals, including empty ones."""

import numpy as np


def paired_gain(matrices):
    """Yield Q through each step, storing two symmetric matrices and two traces."""
    identity = np.eye(2)
    first, second = identity, 2 * identity
    u, v = 2.0, 4.0
    for a in matrices:
        transpose = a.swapaxes(-1, -2)
        first = identity + a @ first @ transpose
        u = u + np.trace(first, axis1=-2, axis2=-1)
        second = u[..., None, None] * identity + a @ second @ transpose
        v = v + np.trace(second, axis1=-2, axis2=-1)
        yield np.sqrt(v)
