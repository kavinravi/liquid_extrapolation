"""Search for invariant sets in probability ratios. The checker uses integer bounds only."""

from fractions import Fraction

import numpy as np

from scripts.action_analysis import softmax
from scripts.simplex_certificate import S, ceil, enclosed, exp_minus


def advance(lo, hi, matrix, dest, q):
    den = matrix[:, dest].T
    num = matrix.T
    order = np.argsort(num[None, :, :] / den[:, None, :], axis=-1)

    def sums(coeff):
        inc = np.take_along_axis(coeff * (hi - lo)[:, None, :], order, axis=-1)
        init = (coeff * lo[:, None, :]).sum(-1, keepdims=True)
        return init + np.concatenate([np.zeros_like(inc[..., :1]), inc.cumsum(-1)], axis=-1)

    a = sums(num[None, :, :])
    b = sums(den[:, None, :])
    reverse = (a[..., :1] + a[..., -1:] - a) / (b[..., :1] + b[..., -1:] - b)
    return (a / b).min(-1) ** q, reverse.max(-1) ** q


def graph(p, rules, q, tolerance, limit=20000):
    n = len(rules[0])
    centers = list(np.eye(n))
    groups = [[i] for i in range(n)]
    states = list(range(n))
    out = []
    pool = np.empty((n, limit, n))
    pool[:, 0, :] = np.eye(n)
    for cur, h in enumerate(centers):
        neighbors = []
        for action, f in enumerate(p):
            t = rules[action][states[cur]]
            w = (h @ f) ** q
            w /= w[t]
            group = groups[t]
            err = np.max(abs(pool[t, : len(group)] - w), 1)
            if err.min() > tolerance:
                if len(centers) >= limit:
                    raise ArithmeticError("Search budget exhausted")
                pool[t, len(group)] = w
                group.append(len(centers))
                states.append(t)
                centers.append(w)
                neighbors.append(group[-1])
            else:
                neighbors.append(group[err.argmin()])
        out.append(neighbors)
    return np.stack(centers), np.array(states), np.array(out).T


def search(w, rules, q, tolerance, scale=1 << 28):
    p = softmax(6 * np.array(w))
    h, s, edges = graph(p, rules, q, tolerance)
    lo = np.maximum(0, np.floor(h * scale - 2) / scale)
    hi = np.ceil(h * scale + 2) / scale
    anchor = np.arange(len(h)), s
    lo[anchor] = hi[anchor] = 1
    active = anchor[0]
    for _ in range(1000):
        x, y = lo.copy(), hi.copy()
        for f, e in zip(p, edges, strict=True):
            idx = e[active]
            a, b = advance(lo[active], hi[active], f, s[idx], q)
            np.minimum.at(x, idx, a)
            np.maximum.at(y, idx, b)
        x = np.where(x < lo, np.maximum(np.floor(x * scale - 1) / scale, 0), lo)
        y = np.where(y > hi, np.ceil(y * scale + 1) / scale, hi)
        x[anchor] = y[anchor] = 1
        active = np.flatnonzero(((x != lo) | (y != hi)).any(1))
        if not len(active):
            return dict(
                states=s.tolist(),
                edges=edges.tolist(),
                scale=scale,
                lo=(lo * scale).astype(np.int64).tolist(),
                hi=(hi * scale).astype(np.int64).tolist(),
            )
        lo, hi = x, y
    raise ArithmeticError("No closure within search budget")


def ratio_order(w):
    """Directed integer coefficients and exact ordering of their component ratios."""
    cols = list(zip(*(enclosed(r, 6) for r in w), strict=True))

    def side(num, den, upper):
        a = [v[upper] for v in num]
        b = [v[1 - upper] for v in den]
        assert min(b) > 0
        order = sorted(range(len(a)), key=lambda i: Fraction(a[i], b[i]), reverse=bool(upper))
        return a, b, order

    return [[(side(num, den, 0), side(num, den, 1)) for num in cols] for den in cols]


def extreme(lo, hi, coeff, upper):
    a, b, order = coeff
    u = sum(x * v for x, v in zip(lo, a, strict=True))
    v = sum(x * y for x, y in zip(lo, b, strict=True))
    for i in order:
        if (a[i] * v > u * b[i]) != upper:
            break
        step = hi[i] - lo[i]
        u += step * a[i]
        v += step * b[i]
    return u, v


def image(lo, hi, coeff, pivot, q, scale):
    low, high = [], []
    for j, (a, b) in enumerate(coeff[pivot]):
        if j == pivot:
            low.append(scale)
            high.append(scale)
            continue
        u, v = extreme(lo, hi, a, False)
        low.append(scale * u**q // v**q)
        u, v = extreme(lo, hi, b, True)
        high.append(ceil(scale * u**q, v**q))
    return low, high


def gap(lo, hi, decoder, desired):
    c = [8 * (Fraction(row[desired]) - Fraction(row[1 - desired])) for row in decoder]
    z = sum(v * (low if v >= 0 else u) for low, u, v in zip(lo, hi, c, strict=True))
    return z / (sum(hi) if z >= 0 else sum(lo))


def verify(w, decoder, rules, colors, q, proof):
    """Every box must decode correctly and be mapped into its claimed neighbor on each input."""
    s, edges, lo, hi, m = (proof[k] for k in ("states", "edges", "lo", "hi", "scale"))
    n = len(colors)
    assert len(s) == len(lo) == len(hi) >= n and s[:n] == list(range(n))
    assert len(edges) == len(w) == len(rules) and all(len(e) == len(s) for e in edges)
    assert type(m) is int and m > 0 and q in (1, 2, 4)
    coeff = [ratio_order(a) for a in w]
    margin = None
    for i, t in enumerate(s):
        assert type(t) is int and 0 <= t < n and len(lo[i]) == len(hi[i]) == n
        assert lo[i][t] == hi[i][t] == m
        assert all(
            type(low) is type(r) is int and 0 <= low <= r
            for low, r in zip(lo[i], hi[i], strict=True)
        )
        if i < n:
            assert sum(lo[i]) == m
        score = gap(lo[i], hi[i], decoder, colors[t])
        assert score > 0
        margin = score if margin is None else min(margin, score)
        for a, e in enumerate(edges):
            j = e[i]
            assert type(j) is int and 0 <= j < len(s) and s[j] == rules[a][t]
            p, r = image(lo[i], hi[i], coeff[a], s[j], q, m)
            assert all(lo[j][k] <= p[k] <= r[k] <= hi[j][k] for k in range(n)), (i, a, j)
    return margin


def logit_image(lo, hi, matrix):
    bounds = []
    for col in zip(*matrix, strict=True):
        left = sum(v * (low if v > 0 else r) for low, r, v in zip(lo, hi, col, strict=True))
        right = sum(v * (r if v > 0 else low) for low, r, v in zip(lo, hi, col, strict=True))
        bounds.append((left / S, right / S))
    peak = max(r for _, r in bounds)
    a = [exp_minus(peak - low)[0] for low, _ in bounds]
    b = [exp_minus(peak - r)[1] for _, r in bounds]
    return [S * x // sum(b) for x in a], [ceil(S * y, sum(a)) for y in b]


def wrong_gap(w, decoder, seq, rules, colors, q):
    """Lower bound on the opposing score at the end of one proposed failure word."""
    n = len(decoder)
    s = seq[0]
    assert 0 <= s < n
    lo = hi = [S * int(i == s) for i in range(n)]
    if q is None:
        ops = [[[6 * Fraction(x) for x in row] for row in a] for a in w]
    else:
        ops = [ratio_order(a) for a in w]
    for a in seq[1:]:
        assert 0 <= a < len(ops)
        s = rules[a][s]
        if q is None:
            lo, hi = logit_image(lo, hi, ops[a])
        else:
            lo, hi = image(lo, hi, ops[a], s, q, S)
    return gap(lo, hi, decoder, 1 - colors[s])
