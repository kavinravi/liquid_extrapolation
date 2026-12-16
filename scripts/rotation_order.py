"""Check the dimension formula against brackets at independent integer matrices."""

from math import comb
from pathlib import Path

import numpy as np

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def modes(m, n, k):
    return sum(
        comb(i + k + m - 1, m - 1) * comb(i + m - 1, m - 1) * comb(n - k - 2 * i + m - 1, m - 1)
        for i in range((n - k) // 2 + 1)
    )


def dimension(m, n):
    if m not in (3, 4) or n < 1:
        raise ValueError((m, n))
    subtract = comb(n + m - 1, m - 1) if n > 1 and n % 2 else 0
    return modes(m, n, 1) - modes(m, n, 2) - subtract


def ranks(m, degree):
    """A nonzero minor mod 1009 gives a lower bound on real polynomial rank."""
    prime = 1009
    letters = np.random.default_rng([49013, m]).integers(0, prime, (m, 128, 3), dtype=np.int64)
    rows = letters
    for n in range(1, degree + 1):
        matrix = rows.reshape(-1, 384).copy()
        basis = []
        for i, r in enumerate(matrix):
            nz = np.flatnonzero(r)
            if len(nz):
                j = nz[0]
                basis.append(i)
                scaled = r * pow(int(r[j]), -1, prime) % prime
                tail = matrix[i + 1 :]
                tail[:] = (tail - tail[:, j, None] * scaled) % prime
        yield len(basis)
        if n < degree:
            rows = np.cross(rows[basis, None], letters[None]).reshape(-1, 128, 3) % prime


def counts(m, last=20):
    free = [0]
    total = ordinary = 3 - m
    checks = list(ranks(m, 6))
    for n in range(1, last + 1):
        # Witt identity m^n = sum_{k|n} k * free[k].
        free.append((m**n - sum(k * free[k] for k in range(1, n) if n % k == 0)) // n)
        d = dimension(m, n)
        check = checks[n - 1] if n <= len(checks) else ""
        assert d <= free[n] and (check == "" or d == check)
        total += d
        ordinary += free[n]
        yield dict(
            m=m,
            degree=n,
            d=d,
            rank_mod_1009=check,
            summary=total,
            free_degree=free[n],
            log_signature=ordinary,
        )


def run():
    if not __debug__:
        raise RuntimeError("Proof checks require assertions")
    out = OUT / "rotation_order"
    out.mkdir(exist_ok=True)
    table = out / "dimensions.csv"
    write_csv(table, [r for m in (3, 4) for r in counts(m)])
    sources = (Path(__file__), ROOT / "notes/rotation_order.md")
    write_json(
        out / "manifest.json",
        dict(
            sources={str(f.relative_to(ROOT)): file_hash(f) for f in sources},
            files={table.name: file_hash(table)},
        ),
    )


if __name__ == "__main__":
    run()
