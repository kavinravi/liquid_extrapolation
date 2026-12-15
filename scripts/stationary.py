"""A finite suffix diagnostic using stationary drift on the permutation tasks."""

import json
from fractions import Fraction
from functools import cache
from math import comb

import numpy as np

from research.evaluate import machine
from scripts.compare import write_csv
from scripts.erasure_rank import reachable
from scripts.sweep_summary import OUT
from scripts.vote_check import S, differences, transitions
from scripts.vote_search import PARENT, SCORES, panel
from src.pilot import ROOT
from study.run import file_hash, write_json


@cache
def suffixes(n):
    table, colors = (a.tolist() for a in machine("echo" + str(n)))
    assert table[0] == list(range(n)) and all(sorted(r) == table[0] for r in table)
    words = reachable(table, frozenset(i for i, c in enumerate(colors) if c), True)
    assert len(words) == comb(n, n // 2) and all(len(a) == n // 2 for a in words)
    return words


def powers(b):
    """For each power of two include Dobrushin's coefficient and the stationary law."""
    low, high = b
    series = []
    for i in range(32):
        left, right = low.min(0), high.max(0)
        # Half the sum of column widths also bounds the distance between any two rows.
        diameter = min(2 * S, (right - left).sum())
        # Stop when outward rounding starts widening the enclosure.
        if series and diameter > series[-1][-1]:
            a, b = series[-1][1]
            return series, (a.min(0), b.max(0))
        series.append((1 << i, (low, high), diameter))
        if diameter == 0 or i == 31:
            return series, (left, right)
        low = (low @ low) // S
        high = -((-(high @ high)) // S)


def apply(matrix, v):
    """Multiply a column with signed entries by a nonnegative interval matrix."""
    low, high = matrix
    x, y = v
    p = low @ x.clip(min=0) + high @ x.clip(max=0)
    q = high @ y.clip(min=0) + low @ y.clip(max=0)
    return p // S, -((-q) // S)


def split(pi, action):
    left, right = pi
    assert left.min() > 0
    x = left @ action[0] // S
    y = -((-(right @ action[1])) // S)
    n = len(left)
    order = sorted(range(n), key=lambda i: Fraction(x[i], right[i]), reverse=True)
    chosen = frozenset(order[: n // 2])
    assert all(x[i] * left[j] > y[j] * right[i] for i in chosen for j in order[n // 2 :])
    delta = np.maximum(np.maximum(left - y, x - right), 0).sum()
    assert delta > 0
    return chosen, delta


def analyze(c):
    n = c.n
    assert c.power == 1 and not c.votes and not c.early
    ops = [np.array(transitions(w, c.rows), dtype=object).transpose(2, 0, 1) for w in c.w]
    series, pi = powers(ops[0])
    zero, one = differences(c)
    score = np.array(one, dtype=object), -np.array(zero, dtype=object)
    spread = score[1].max() - score[0].min()
    assert spread > 0
    for a in (1, 2):
        group, delta = split(pi, ops[a])
        word = suffixes(n)[group]
        v = score
        labels = c.colors
        for symbol in reversed(word):
            v = apply(ops[symbol], v)
            labels = labels[c.rules[symbol]]
        assert frozenset(np.flatnonzero(labels)) == group
        w = apply(ops[a], v)
        expected = labels, labels[c.rules[a]]

        def margins(bounds, truth):
            x, y = bounds
            return np.where(truth, x, -y), np.where(truth, y, -x)

        def failure(pair, count):
            for idx, (bounds, truth) in enumerate(zip(pair, expected, strict=True)):
                _, upper = margins(bounds, truth)
                i = int(upper.argmin())
                if upper[i] < 0:
                    return dict(
                        marker=i,
                        waits=count,
                        insert=idx * a if idx else "",
                        length=1 + count + idx + len(word),
                        wrong=str(Fraction(-upper[i], S)),
                    )
            return None

        gamma = margins(v, labels)[0].min()
        first = failure((v, w), 0)
        predicted = 0
        if gamma > 0:
            for count, b, diameter in series:
                miss = failure((apply(b, v), apply(b, w)), count)
                first = first or miss
                # gamma/S * delta/S > 4 * spread/S * diameter/(2*S).
                if gamma * delta > 2 * spread * diameter:
                    assert miss
                    predicted = count
                    break
            assert predicted
        else:
            assert first and first["insert"] == ""
        yield dict(
            action=a,
            suffix=json.dumps(word),
            drift_lower=str(Fraction(delta, S)),
            gamma_lower=str(Fraction(gamma, S)),
            bound_waits=predicted,
            **first,
        )


def run():
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    rows = []
    for key, t, c in panel():
        if c.power == 1 and not c.votes and "_echo" in key:
            rows.extend(dict(key=key, trial=t["trial"], id_ok=t["id_ok"], **r) for r in analyze(c))
    assert len(rows) == 768
    dest = OUT / "stationary"
    dest.mkdir(exist_ok=True)
    write_csv(dest / "scores.csv", rows)
    src = [
        "notes/stationary.md",
        "scripts/stationary.py",
        "scripts/vote_check.py",
        "scripts/vote_search.py",
        "scripts/erasure_rank.py",
        "scripts/simplex_certificate.py",
        "research/evaluate.py",
    ]
    src.extend(str(p.relative_to(ROOT)) for p in (PARENT / "plan.json", SCORES / "parameters.csv"))
    write_json(
        dest / "manifest.json",
        dict(
            study=json.loads((PARENT / "plan.json").read_text())["identity"],
            sources={f: file_hash(ROOT / f) for f in src},
            files={"scores.csv": file_hash(dest / "scores.csv")},
        ),
    )
    print(
        len(rows),
        "certified mistakes,",
        sum(r["bound_waits"] > 0 for r in rows),
        "positive short margins",
    )


if __name__ == "__main__":
    run()
