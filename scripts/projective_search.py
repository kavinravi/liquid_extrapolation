"""Finite-depth enclosures for positive powers and mixtures of logits."""

import math
from fractions import Fraction
from functools import cache

import numpy as np

from scripts.ratio_certificate import wrong_gap
from scripts.simplex_certificate import S, ceil, enclosed, exp_minus

B = 1 << 26


@cache
def exp_digits(upper):
    table = []
    for shift in (0, 8, 16, 24):
        values = [exp_minus(Fraction(j << shift, B))[upper] for j in range(256)]
        table.append([ceil(B * v, S) if upper else B * v // S for v in values])
    return np.array(table, np.int64)


def exp_bound(v, upper):
    """Directed exponential of a signed fixed-point score difference."""
    assert np.abs(v).max() <= 16 * B
    value = np.full_like(v, B)
    for j in range(4):
        digit = (np.abs(v) >> (8 * j)) & 255
        low = exp_digits(False)[j, digit]
        high = exp_digits(True)[j, digit]
        up = np.logical_xor(v > 0, upper)
        value = (value * np.where(up, high, low) + up * (B - 1)) // B
    if (v > 0).any():
        a = value[v > 0]
        if (a < B // 32).any():
            raise ArithmeticError("Wide logit box")
        value[v > 0] = (B * B + upper * (a - 1)) // a
    return value


def prepare(w, power):
    """Sort the vertices for each choice of output pivot and rival."""
    n = len(w)
    if power:
        c = np.array(
            [[(B * a // S, ceil(B * b, S)) for a, b in enclosed(row, 6)] for row in w],
            np.int64,
        )
        assert 0 <= c.min() <= c.max() <= B
        score = c[..., 0]
    else:
        score = np.array([[math.floor(6 * B * Fraction(x)) for x in row] for row in w], np.int64)
        assert np.max(abs(score)) < 8 * B
    terms = []
    for side in (0, 1):
        if power:
            num = np.broadcast_to(c[..., side].T, (n, n, n))
            den = np.broadcast_to(c[..., 1 - side].T[:, None, :], num.shape)
            assert den.min() > 0
            idx = np.array(
                [
                    [
                        sorted(
                            range(n),
                            key=lambda i: Fraction(int(a[i]), int(b[i])),
                            reverse=bool(side),
                        )
                        for a, b in zip(aa, bb, strict=True)
                    ]
                    for aa, bb in zip(num, den, strict=True)
                ]
            )
        else:
            num = score.T[None] - score.T[:, None] + (2 * side - 1)
            den = np.ones_like(num)
            idx = np.argsort(-num if side else num)
        terms.append((idx, np.take_along_axis(num, idx, -1), np.take_along_axis(den, idx, -1)))
    return score, terms


def bound(lo, hi, pivot, terms, power, upper):
    """Include all sorted vertices, rounding every quotient and power outward."""
    idx, a, b = (m[pivot] for m in terms)
    rows = np.arange(len(lo))[:, None, None]
    start = lo[rows, idx]
    step = hi[rows, idx] - start

    def sums(c):
        base = (start * c).sum(-1, keepdims=True)
        return np.concatenate((base, base + (step * c).cumsum(-1)), axis=-1)

    p, q = sums(a), sums(b)
    if power:
        p = (p + upper * (B - 1)) // B * B
        q = (q + (1 - upper) * (B - 1)) // B
    if np.min(q) <= 0:
        raise ArithmeticError("No positive denominator at this resolution")
    ratios = (p + upper * (q - 1)) // q
    v = (ratios.max if upper else ratios.min)(-1)
    if power:
        for _ in range(power // 2):
            if np.max(v) > 32 * B:
                raise ArithmeticError("Wide power box")
            v = (v * v + upper * (B - 1)) // B
    else:
        v = exp_bound(v, upper)
    v[np.arange(len(lo)), pivot] = B
    return v


def push(lo, hi, op, power):
    assert len(lo) and (lo >= 0).all() and (lo <= hi).all()
    if hi.max() > 48 * B or hi.sum(1).max() > 48 * B:
        raise ArithmeticError("Ratio mass too large")
    score, terms = op
    # A different pivot changes only the representation of the box.
    pivot = ((lo + hi) @ score).argmax(1)
    a, b = np.empty_like(lo), np.empty_like(lo)
    for start in range(0, len(lo), 1024):
        sl = slice(start, start + 1024)
        for side, out in enumerate((a, b)):
            out[sl] = bound(lo[sl], hi[sl], pivot[sl], terms[side], power, side)
    return a, b, pivot


def merge(low, high, pivot, state, resolution):
    rivals = low + high
    ix = np.arange(len(rivals))
    rivals[ix, pivot] = 0
    first = rivals.argmax(1)
    x = (rivals[ix, first] * resolution + B) // (2 * B)
    rivals[ix, first] = 0
    second = rivals.argmax(1)
    y = (rivals[ix, second] * resolution + 3 * B) // (6 * B)
    label = np.column_stack((state, pivot, first, second, x, y))
    _, idx, back = np.unique(label, axis=0, return_index=True, return_inverse=True)
    lo, hi = low[idx], high[idx]
    np.minimum.at(lo, back, low)
    np.maximum.at(hi, back, high)
    parents = np.argsort(back)
    s = len(state) // 3
    edges = np.r_[0, np.bincount(back).cumsum()], parents % s, (parents // s).astype(np.uint8)
    return lo, hi, state[idx], edges


def nonlinear_search(
    w, decoder, rules, colors, q, limit, resolution, budget=120000, *, census=None
):
    """Certify all shorter lengths, undoing merges only where margins are uncertain."""
    assert q in (None, 2, 4) and 2 <= len(colors) <= 16
    n = len(colors)
    ops = [prepare(a, q) for a in w]
    diff = [Fraction(b) - Fraction(a) for a, b in decoder]
    assert max(abs(x) for x in diff) < 8
    dec = np.array([[math.ceil(sign * B * x) for x in diff] for sign in (1, -1)], np.int64)
    layers = []
    state = np.arange(n)
    lo = hi = B * np.eye(n, dtype=np.int64)
    costs = []

    def possible(left, right, s):
        if right.max() > 48 * B or right.sum(1).max() > 48 * B:
            raise ArithmeticError("Wide output box")
        d = dec[colors[s]]
        return (np.where(d > 0, right, left) * d).sum(-1) >= 0

    for depth in range(limit):
        todo = np.flatnonzero(possible(lo, hi, state))
        final = state[todo]
        suffix = np.empty((len(todo), 0), dtype=np.uint8)
        cost = len(lo)
        for a, b, (starts, parents, letters) in reversed(layers):
            if not len(todo):
                break
            count = starts[todo + 1] - starts[todo]
            if count.sum() > budget:
                raise ArithmeticError("Too many ambiguous paths")
            ii = np.arange(count.sum()) + np.repeat(starts[todo] - count.cumsum() + count, count)
            todo = parents[ii]
            suffix = np.c_[letters[ii], np.repeat(suffix, count, axis=0)]
            left, right = a[todo], b[todo]
            cost += len(todo) * suffix.shape[1]
            for symbols in suffix.T:
                for i, op in enumerate(ops):
                    subset = symbols == i
                    if subset.any():
                        left[subset], right[subset], _ = push(left[subset], right[subset], op, q)
            final = np.repeat(final, count)
            keep = possible(left, right, final)
            todo, suffix, final = todo[keep], suffix[keep], final[keep]
        costs.append(cost)
        for i, word in zip(todo, suffix, strict=True):
            seq = [int(i), *word.tolist()]
            gap = wrong_gap(w, decoder, seq, rules.tolist(), colors.tolist(), q)
            if gap > 0:
                if census is not None:
                    census.append((seq, gap))
                    continue
                return seq, costs
            assert wrong_gap(w, decoder, seq, rules.tolist(), (1 - colors).tolist(), q) > 0
        if depth + 1 < limit:
            bounds = [push(lo, hi, op, q) for op in ops]
            a, b, pivot = (np.concatenate(v) for v in zip(*bounds, strict=True))
            if b.max() > 48 * B:
                raise ArithmeticError("Wide pivot box")
            x, y, s, edges = merge(a, b, pivot, rules[:, state].ravel(), resolution)
            if len(x) > budget:
                raise ArithmeticError("Too many boxes")
            layers.append((lo, hi, edges))
            lo, hi, state = x, y, s
    return None, costs
