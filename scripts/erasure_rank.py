"""Generate and check finite witnesses for the rank obstruction and the one-coordinate lift."""

from collections import deque

import numpy as np

from research.evaluate import machine
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def reachable(table, start, backwards):
    paths = {start: ()}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for a, action in enumerate(table):
            if backwards:
                new = frozenset(i for i, z in enumerate(action) if z in current)
                word = (a,) + paths[current]
            else:
                new = frozenset(action[i] for i in current)
                word = paths[current] + (a,)
            if new not in paths:
                paths[new] = word
                queue.append(new)
    return paths


def witness(table, colors, size):
    states = frozenset(range(len(colors)))
    images = reachable(table, states, False)
    targets = reachable(table, frozenset(i for i in states if colors[i]), True)
    common = [s for s in images if len(s) == size and s in targets]
    # A shared point makes every pair intersect. Equal cardinalities ensure a difference.
    anchor = max(sorted(states), key=lambda i: sum(i in s for s in common))
    sets = sorted((s for s in common if anchor in s), key=lambda s: tuple(sorted(s)))
    return dict(
        images=len(images),
        targets=len(targets),
        matched=len(common),
        anchor=anchor,
        prefixes=[images[s] for s in sets],
        suffixes=[targets[s] for s in sets],
    )


def verify(table, colors, proof):
    """Check the condition directly by executing concatenated words from every start."""
    prefix, suffix = proof["prefixes"], proof["suffixes"]
    n = len(colors)
    assert len(prefix) == len(suffix) >= n and set(colors) == {0, 1}

    def labels(word):
        states = list(range(n))
        for a in word:
            assert 0 <= a < len(table)
            states = [table[a][i] for i in states]
        return {colors[i] for i in states}

    for j, w in enumerate(suffix):
        assert labels(w) == {0, 1}
        for i, v in enumerate(prefix):
            assert labels(v + w) == ({1} if i == j else {0, 1})


def lift(table, colors):
    """Integer numerators. All probabilities have denominator (n+1)*2*n^2."""
    n = len(colors)
    k = 2 * n**2
    size = n + 1
    eye = np.eye(size, dtype=np.int64)
    centered = size * eye - 1
    decoder = np.array([2 * i - 1 for i in colors])
    decoder = np.r_[decoder, -decoder.sum()]
    matrices = []
    for f in table:
        upper = k + centered[np.asarray(f)]
        lower = k - centered[np.asarray(f)].sum(0)
        matrix = np.vstack([upper, lower])
        assert np.min(matrix) > 0
        assert (matrix.sum(1) == size * k).all() and (matrix.sum(0) == size * k).all()
        np.testing.assert_array_equal(centered[:n] @ matrix, size * centered[np.asarray(f)])
        matrices.append(matrix)
    assert decoder.sum() == 0
    return np.stack(matrices), size * k, decoder


def universal(n):
    if n < 3:
        raise ValueError("Expected at least three states")
    table = [[(i + 1) % n for i in range(n)], [1, 0, *range(2, n)], [1, *range(1, n)]]
    return table, [int(i == 0) for i in range(n)]


def check_universal(n):
    table, colors = universal(n)
    states = frozenset(range(n))
    images = reachable(table, states, False)
    suffixes = reachable(table, frozenset([0]), True)
    assert len(images) == (1 << n) - 1 and len(suffixes) == (1 << n)
    missing = [states - {i} for i in range(n)]
    proof = dict(prefixes=[images[x] for x in missing], suffixes=[suffixes[x] for x in missing])
    verify(table, colors, proof)
    lift(table, colors)
    return proof


def run():
    table, colors = (t.tolist() for t in machine("erase12"))
    proof = witness(table, colors, 4)
    assert table[0] == list(range(12))
    verify(table, colors, proof)
    matrices, denom, decoder = lift(table, colors)
    record = dict(
        table=table,
        colors=colors,
        **proof,
        matrices=matrices.tolist(),
        denominator=denom,
        decoder=decoder.tolist(),
        families={str(i): check_universal(i) for i in (3, 4, 5, 8, 12)},
        sources={
            p: file_hash(ROOT / p)
            for p in ("scripts/erasure_rank.py", "research/evaluate.py", "notes/erasure_rank.md")
        },
    )
    write_json(OUT / "erasure.json", record)
    print(
        proof["images"], proof["targets"], proof["matched"], proof["anchor"], len(proof["prefixes"])
    )


if __name__ == "__main__":
    run()
