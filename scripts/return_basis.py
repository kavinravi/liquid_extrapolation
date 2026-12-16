"""Exact completion from short switch patterns, including a small modular rank check."""

from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from math import comb

import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT


def words(n):
    for a in range(2**n):
        yield format(a, f"0{n}b")


def count(n, stages, shared=False):
    """When shared, the last stage has a single speed across both modes."""
    return sum(comb(n, k) for k in range(2 * stages - int(shared)))


def queries(n, stages, shared=False):
    """Allow empty first slot and do not allow empty internal slots."""
    slots = 2 * stages - int(shared)
    for k in range(min(n + 1, slots)):
        for cuts in combinations(range(n), k):
            ends = (*cuts, n)
            # A length n row with k changes, counting a leading 1 as a change.
            yield "".join(
                str(i % 2) * (b - a)
                for i, (a, b) in enumerate(zip((0, *cuts), ends, strict=True))
            )


def two_stage(word, shared=True):
    """Write a step response as a signed sum of at most one term per mode run."""
    require(word and set(word) <= {"0", "1"}, "Expected a binary path")
    n = len(word)
    x = word.count("0")
    y = n - x
    w = Counter({"0" * x + "1" * y: 1})
    i = j = 0
    for t, m in enumerate(word):
        if m == "1":
            j += 1
            continue
        if j:
            # Move this zero left over the ones in the sorted prefix.
            tail = "0" * (n - t - 1) if shared else "0" * (x - i - 1) + "1" * (y - j)
            w["0" * i + "1" * j + "0" + tail] += 1
            w["0" * (i + 1) + "1" * j + tail] -= 1
        i += 1
    return {u: a for u, a in w.items() if a}


@lru_cache(maxsize=8192)
def reduce_word(word, stages, shared=False):
    """Straighten disjoint descents. Intended only for small exact checks."""
    require(word and set(word) <= {"0", "1"} and stages > 0, "Bad path or order")
    # After stages-1 commutators, only the last coordinate can survive.
    # Its subsequent decay is identical for the two modes when shared.
    end = len(word) - int(shared)
    cuts = [i for i in range(end - 1) if word[i : i + 2] == "10"]
    if shared and word[-1] == "1" and len(cuts) >= stages - 1:
        pairs = cuts[: stages - 1]
        last = True
    else:
        pairs = [i for i in range(len(word) - 1) if word[i : i + 2] == "10"]
        if len(pairs) < stages:
            return ((word, 1),)
        pairs = pairs[:stages]
        last = False
    result = Counter()
    for mask in range(1, 1 << stages):
        u = list(word)
        for k, i in enumerate(pairs):
            if mask >> k & 1:
                u[i : i + 2] = "01"
        if last and mask >> (stages - 1):
            u[-1] = "0"
        sign = 1 if mask.bit_count() % 2 else -1
        for key, num in reduce_word("".join(u), stages, shared):
            result[key] += sign * num
    return tuple(sorted((key, num) for key, num in result.items() if num))


def modular_check(n, stages, shared):
    """A lower triangular transition for each mode with random integer entries."""
    prime = 65521
    rng = np.random.default_rng([280517, n, stages, shared])
    pivots = list(queries(n, stages, shared))
    require(
        len(set(pivots)) == len(pivots) == count(n, stages, shared),
        "Incorrect basis size",
    )
    # Check the formal triangular calculation over a small prime field.
    m = rng.integers(1, prime, (2, len(pivots) + 4, stages, stages))
    m = np.tril(m)
    if shared:
        m[1, :, -1, -1] = m[0, :, -1, -1]
    init = np.ones((len(pivots) + 4, stages, 1), dtype=np.int64)
    table = {"": init}
    for _ in range(n):
        table = {
            s + str(i): (a @ v) % prime
            for i, a in enumerate(m)
            for s, v in table.items()
        }
    vals = {s: v[:, -1, 0] for s, v in table.items()}
    sizes = []
    for s, b in vals.items():
        terms = dict(reduce_word(s, stages, shared))
        require(
            all(key in pivots for key in terms) and sum(terms.values()) == 1,
            "Wrong queries",
        )
        require(
            not np.any((sum(vals[q] * w for q, w in terms.items()) - b) % prime),
            "Expansion failed",
        )
        if stages == 2:
            require(terms == two_stage(s, shared), "Two constructions disagree")
        sizes.append(sum(abs(w) for w in terms.values()))
    a = np.stack([vals[key] for key in pivots], axis=1)
    for j in range(len(pivots)):
        ids = np.flatnonzero(a[j:, j])
        require(len(ids) > 0, "Rank check failed")
        a[[j, j + ids[0]]] = a[[j + ids[0], j]]
        pivot = a[j] * pow(int(a[j, j]), -1, prime) % prime
        a[j + 1 :] = (a[j + 1 :] - a[j + 1 :, j, None] * pivot) % prime
    return dict(
        n=n,
        stages=stages,
        shared=int(shared),
        targets=2**n,
        queries=len(pivots),
        max_l1=max(sizes),
    )


if __name__ == "__main__":
    data = [
        modular_check(n, d, s)
        for d, s, n in product((1, 2, 3), (True, False), range(1, 9))
    ]
    write_csv(OUT / "return_basis.csv", data)
    print(len(data), "settings", sum(r["targets"] for r in data), "reconstructions")
