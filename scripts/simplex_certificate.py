"""Sufficient uniform robustness test for power-normalized stochastic recurrences.

All acceptance comparisons are integer operations on enclosures of the real model.
The target transition system is used only by distinguish(), after power selection.
"""

from collections import deque
from fractions import Fraction

import numpy as np

S = 1 << 144
D = 1000
STATE, INPUT, DISTURBANCE = 10, 1, 1  # In thousandths of total variation.
POWERS = (1, 2, 4, 8, 16, 32, 64)


def ceil(a, b):
    return -(-a // b)


def exp_minus(x):
    """Directed fixed point bounds on exp(-x), from (1-u)^M <= exp(-Mu) <= (1+u)^(-M)."""
    if not 0 <= x < 1 << 32:
        raise ValueError("Unexpected logit range")
    k = 64
    u = Fraction(x) / (1 << k)
    a, b = u.numerator, u.denominator
    lo = S * (b - a) // b
    hi = ceil(S * b, b + a)
    for _ in range(k):
        lo, hi = lo * lo // S, ceil(hi * hi, S)
    return lo, hi


def enclosed(row, scale):
    z = [Fraction(float(x)) * Fraction(scale) for x in row]
    peak = max(z)
    left, right = zip(*(exp_minus(peak - x) for x in z), strict=True)
    a, b = sum(left), sum(right)
    return [(S * lo // b, ceil(S * hi, a)) for lo, hi in zip(left, right, strict=True)]


def cap_margin(decoder, colors):
    # Decoder weights are stored float32, interpreted as exact dyadic numbers.
    weights = [[Fraction(float(x)) for x in row] for row in decoder]
    margin = None
    for i, c in enumerate(colors):
        for j in range(len(weights[i])):
            if c == j:
                continue
            diff = [row[c] - row[j] for row in weights]
            lower = ((D - STATE) * diff[i] + STATE * min(diff)) / D
            margin = lower if margin is None else min(margin, lower)
    return margin * 8


def worst_ratio(box, table):
    """Max rival/target bound at all product vertices of both probability caps."""
    n = len(table[0])
    top, bottom, witness = 0, 1, None
    for a, action in enumerate(table):
        for b in range(len(table)):
            rows = [
                [
                    ((D - INPUT) * u + INPUT * v, (D - INPUT) * w + INPUT * z)
                    for (u, w), (v, z) in zip(r, s, strict=True)
                ]
                for r, s in zip(box[a], box[b], strict=True)
            ]
            for i, target in enumerate(action):
                base = rows[i]
                for k, row in enumerate(rows):
                    lo = (D - STATE) * base[target][0] + STATE * row[target][0]
                    if lo <= 0:
                        raise ArithmeticError("Zero lower bound")
                    for j in range(n):
                        if j == target:
                            continue
                        hi = (D - STATE) * base[j][1] + STATE * row[j][1]
                        if hi * bottom > lo * top:
                            top, bottom = hi, lo
                            witness = (a, i, b, k, j)
    return Fraction(top, bottom), witness


def certify(weights, decoder, scale=6):
    """Choose power from weights alone. A failed sufficient test is inconclusive."""
    weights, decoder = np.asarray(weights), np.asarray(decoder)
    if not (np.isfinite(weights).all() and np.isfinite(decoder).all() and 0 < scale <= 32):
        raise ValueError("Expected finite parameters and positive scale")
    n = len(decoder)
    if weights.shape != (3, n, n) or decoder.ndim != 2 or decoder.shape[1] < 2 or n < 2:
        raise ValueError("Expected three square transition matrices and a linear readout")
    table, colors = weights.argmax(-1).tolist(), decoder.argmax(-1).tolist()
    margin = cap_margin(decoder, colors)
    box = [[enclosed(row, scale) for row in matrix] for matrix in weights]
    ratio, corner = worst_ratio(box, table)
    selected = None
    if margin > 0 and ratio < 1:
        for q in POWERS:
            if (n - 1) * (D - STATE + DISTURBANCE) * ratio.numerator**q <= (
                STATE - DISTURBANCE
            ) * ratio.denominator**q:
                selected = q
                break
    return dict(
        table=table,
        colors=colors,
        power=selected,
        ratio=str(ratio),
        margin=str(margin),
        witness=corner,
        vertices=9 * n * n,
    )


def distinguish(first, second):
    """Return a shortest disagreement of two exact deterministic transducers, or None."""
    (ta, ya), (tb, yb) = first, second
    if len(ya) != len(yb) or len(ta) != len(tb):
        raise ValueError("Incompatible initial alphabet or action set")
    todo = deque((i, i, [i]) for i in range(len(ya)))
    seen = set()
    while todo:
        i, j, word = todo.popleft()
        if (i, j) in seen:
            continue
        seen.add((i, j))
        if ya[i] != yb[j]:
            return word
        for symbol in range(len(ta)):
            todo.append((ta[symbol][i], tb[symbol][j], [*word, symbol]))
    return None
