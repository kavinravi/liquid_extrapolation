"""Frequency rows of a norm-preserving, controlled exchange of two phases."""

from math import gcd


def frequency(word):
    p = q = 1
    for bit in reversed(word):
        if bit == 0:
            q += p
        elif bit == 1:
            p += q
        else:
            raise ValueError("Expected binary commands")
    return p, q


def commands(p, q):
    if min(p, q) < 1 or gcd(p, q) != 1:
        raise ValueError("Expected a primitive positive row")
    bits = []
    while p != q:
        if q > p:
            bits.append(0)
            q -= p
        else:
            bits.append(1)
            p -= q
    return tuple(bits)


def quadrature(p, q):
    """Preparation in quarter turns for sin((p-1) eta[0] + (q-1) eta[1])."""
    if p % 2:
        return -p % 4, 0
    if q % 2:
        return 0, -q % 4
    raise ValueError("At least one component must be odd")
