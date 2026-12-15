"""Check exact word inequalities and invariant regions on the fitted stochastic models."""

from fractions import Fraction
from math import floor
from itertools import product

from scripts.ratio_certificate import image, ratio_order, wrong_gap
from scripts.simplex_certificate import S, ceil, enclosed

# Two near-critical self loops in one 12-state fit. Split only during verification.
CUTS = {2: (7, [0, 4]), 0: (2, [9, 10])}
PARTS = 5


def transitions(w, votes):
    rows = [enclosed(r, 6) for r in w]
    for _ in range(votes):
        for i, row in enumerate(rows):
            bottom = max(0, S * S - sum(b * b for _, b in row))
            top = S * S - sum(a * a for a, _ in row)
            rows[i] = [
                (a * (bottom + a * S) // (S * S), min(S, ceil(b * (top + b * S), S * S)))
                for a, b in row
            ]
    return rows


def differences(c):
    """Lower bounds on both signed margins for each pure state."""
    if c.mix:
        rows = [enclosed(r, 8) for r in c.decoder]
        return [[r[j][0] - r[1 - j][1] for r in rows] for j in (0, 1)]
    return [
        [floor(8 * S * (Fraction(r[j]) - Fraction(r[1 - j]))) for r in c.decoder] for j in (0, 1)
    ]


def margin(lo, hi, diff):
    value = sum(a * (x if a >= 0 else y) for a, x, y in zip(diff, lo, hi, strict=True))
    return Fraction(value, S * sum(hi if value >= 0 else lo))


def majority_bounds(lo, hi, m, count):
    """Outward integer bounds on voting, for a box of probability ratios."""
    for _ in range(count):

        def noise(row):
            d = sum(row)
            return d * d - sum(x * x for x in row), d

        small, large = noise(lo), noise(hi)

        def one(x, upper):
            a, d = large if upper == (x <= m) else small
            num, den = x * (a + x * d), a + m * d
            return ceil(num, den) if upper else num // den

        lo, hi = [one(x, False) for x in lo], [one(x, True) for x in hi]
    return lo, hi


def waiting(c, marker, length):
    """A marker followed by 2^k waits on a positive linear transition."""
    assert 0 <= marker < c.n and length > 0 and not length & (length - 1)
    assert c.power == 1 and not c.votes and not c.early and c.rules[0, marker] == marker
    m = transitions(c.w[0], c.rows)
    for _ in range(length.bit_length() - 1):
        cols = list(zip(*m, strict=True))
        m = [
            [
                (
                    sum(x[0] * y[0] for x, y in zip(r, z, strict=True)) // S,
                    min(S, ceil(sum(x[1] * y[1] for x, y in zip(r, z, strict=True)), S)),
                )
                for z in cols
            ]
            for r in m
        ]
    lo, hi = zip(*m[marker], strict=True)
    return margin(lo, hi, differences(c)[1 - c.colors[marker]])


def counterexample(c, word):
    assert word and all(type(x) is int for x in word)
    rules, colors = c.rules.tolist(), c.colors.tolist()
    if not c.mix and not c.votes and not c.rows:
        return wrong_gap(c.w, c.decoder, word, rules, colors, c.power or None)
    s = word[0]
    assert 0 <= s < c.n and c.power
    lo = hi = [S * int(i == s) for i in range(c.n)]
    ops = {}
    for j, a in enumerate(word[1:], 1):
        assert 0 <= a < 3
        s = rules[a][s]
        if c.rows:
            if a not in ops:
                ops[a] = transitions(c.w[a], c.rows)
            lo, hi = zip(
                *[
                    (
                        sum(x * v[0] for x, v in zip(lo, col, strict=True)) // S,
                        ceil(sum(x * v[1] for x, v in zip(hi, col, strict=True)), S),
                    )
                    for col in zip(*ops[a], strict=True)
                ],
                strict=True,
            )
        else:
            if a not in ops:
                ops[a] = ratio_order(c.w[a])
            lo, hi = image(lo, hi, ops[a], s, c.power, S)
            if not c.early or j < len(word) - 1:
                lo, hi = majority_bounds(lo, hi, S, c.votes)
    return margin(lo, hi, differences(c)[1 - colors[s]])


def cap(c, m=1 << 32):
    """Search and check a state-specific bound on the mass outside the true state."""
    assert c.power > 1 or c.votes
    diffs = differences(c)
    lower = [[a for a, _ in r] for table in c.w for r in transitions(table, 0)]
    edges = []
    for a, f in enumerate(c.rules.tolist()):
        block = lower[a * c.n : (a + 1) * c.n]
        for i, j in enumerate(f):
            edges.append((i, j, block[i][j], min(row[j] for row in block)))
    error = [0] * c.n
    for _ in range(2048):
        new = error.copy()
        observed = error.copy()
        for i, j, p, q in edges:
            e = m - ((m - error[i]) * p + error[i] * q) // S
            if c.early:
                observed[j] = max(observed[j], e)
            if c.power > 1:
                e = ceil(m * e**c.power, e**c.power + (m - e) ** c.power)
            for _ in range(c.votes):
                e = ceil(e * e * (3 * m - 2 * e), m * m)
            new[j] = max(new[j], e)
        if new == error:
            gap = min(
                (m - e) * diffs[c.colors[i]][i] + e * min(diffs[c.colors[i]])
                for i, e in enumerate(observed)
            )
            if gap > 0:
                return Fraction(gap, S * m), error
            break
        if max(new) == m:
            break
        error = new
    return None


def subdivisions(lo, hi, axes):
    assert len(axes) == len(set(axes)) == 2 and all(0 <= i < len(lo) for i in axes)
    for offsets in product(range(PARTS), repeat=2):
        x, y = [v * PARTS for v in lo], [v * PARTS for v in hi]
        for i, j in zip(axes, offsets, strict=True):
            x[i] += j * (hi[i] - lo[i])
            y[i] = x[i] + hi[i] - lo[i]
        yield x, y


def verify(c, proof):
    """Induction on words. Check the labels on vertices or the pre-vote labels on edges."""
    assert (c.power > 1 or c.votes) and not c.rows
    states, edges, lo, hi, m = (proof[k] for k in ("states", "edges", "lo", "hi", "scale"))
    assert type(m) is int and m > 0
    assert len(states) == len(lo) == len(hi) >= c.n and states[: c.n] == list(range(c.n))
    assert len(edges) == 3 and all(len(row) == len(states) for row in edges)
    ops = [ratio_order(w) for w in c.w]
    diffs = differences(c)
    lower = Fraction(min(diffs[y][i] for i, y in enumerate(c.colors)), S)
    assert lower > 0
    for i, s in enumerate(states):
        assert type(s) is int and 0 <= s < c.n and len(lo[i]) == len(hi[i]) == c.n
        assert lo[i][s] == hi[i][s] == m
        assert all(
            type(x) is type(y) is int and 0 <= x <= y for x, y in zip(lo[i], hi[i], strict=True)
        )
        if i < c.n:
            assert sum(lo[i]) == m
        if not c.early:
            lower = min(lower, margin(lo[i], hi[i], diffs[c.colors[s]]))
        for a, t in enumerate(c.rules[:, s]):
            j = edges[a][i]
            assert type(j) is int and 0 <= j < len(states) and states[j] == t
            boxes = [(lo[i], hi[i])]
            if proof.get("refine") and a in CUTS and s == CUTS[a][0]:
                boxes = subdivisions(lo[i], hi[i], CUTS[a][1])
            for x, y in boxes:
                p, q = image(x, y, ops[a], int(t), c.power, S)
                if c.early:
                    lower = min(lower, margin(p, q, diffs[c.colors[t]]))
                p, q = majority_bounds(p, q, S, c.votes)
                assert all(
                    lo[j][k] * S <= p[k] * m <= q[k] * m <= hi[j][k] * S for k in range(c.n)
                ), (i, a, j)
        assert lower > 0
    return lower
