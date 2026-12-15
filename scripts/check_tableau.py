"""Check interpolation order by two independent constructions of each rooted-tree coefficient."""

from fractions import Fraction
from math import comb, prod
from pathlib import Path

from offgrid.tableau import choose, tableau
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def trees(n):
    """Encode a rooted tree as a sorted list of indices of its child trees."""
    sizes = []

    def forest(total, start=0):
        if not total:
            yield ()
            return
        for i in range(start, len(sizes)):
            if sizes[i] > total:
                break
            for children in forest(total - sizes[i], i):
                yield (i, *children)

    for size in range(1, n + 1):
        for children in forest(size - 1):
            sizes.append(size)
            yield size, children


def orbit(t, numbers):
    """Evaluate the polynomial given its values at consecutive integers."""
    result = 0
    for j in range(len(numbers)):
        result += numbers[0] * choose(t, j)
        numbers = [b - a for a, b in zip(numbers, numbers[1:])]
    return result


def tree_counts(t, m):
    _, a, b = tableau(t, m)
    n = len(b)
    stages, exact = [], []
    counts = [0] * n
    # Ignore symmetry factors on both sides. The target is evaluated by literal iteration.
    for order, children in trees(n):
        f = [prod(stages[j][i] for j in children) for i in range(n)]
        value = sum(c * d for c, d in zip(b, f, strict=True))
        result = [0]
        for i in range(n):
            result.append(result[-1] + prod(exact[j][i] for j in children))
        if value != orbit(t, result[: order + 1]):
            raise ArithmeticError(f"Wrong tree weight {t}/{order}/{children}")
        stages.append([sum(x * y for x, y in zip(row, f)) for row in a])
        exact.append(result)
        counts[order - 1] += 1
    return counts


def identities(t, m):
    """Check energy kernel, quadrature and the negative square in exact arithmetic."""
    c, a, b = tableau(t, m)
    n = 2 * m
    assert all(1 >= b[i] >= b[i + 1] >= 0 for i in range(m - 1)) and 0 <= b[0] <= 1
    assert all(sum(row) == node for row, node in zip(a, c, strict=True))
    for k in range(n):
        assert sum(bi * choose(ci, k) for bi, ci in zip(b, c, strict=True)) == choose(t, k + 1)
    for i in range(n):
        energy = [
            (b[i] if i == j else b[i] * a[i][j] if i > j else b[j] * a[j][i]) - b[i] * b[j]
            for j in range(n)
        ]
        for k in range(m):
            assert sum(e * x**k for e, x in zip(energy, c, strict=True)) == 0
            assert sum(coef * choose(x, k) for coef, x in zip(a[i], c)) == choose(c[i], k + 1)

    def q(x):
        return sum(
            (-1) ** (m - j) * comb(m, j) * choose(x + j, m) * choose(x + j - t, m)
            for j in range(m + 1)
        )

    total = [0]
    for x in range(n + 1):
        total.append(total[-1] + q(x) ** 2)
    signed = orbit(t, total)
    assert signed == comb(n, m) * choose(t + m, n + 1)
    assert not m - 1 < t < m or signed < 0
    return signed


def main():
    if not __debug__:
        raise RuntimeError("Proof checks require assertions")
    dest = OUT / "tableau"
    rows = []
    for m in range(1, 7):
        for gap in (Fraction(-1, 2), Fraction(1, 3)):
            t = m + gap
            signed = identities(t, m)
            counts = tree_counts(t, m)
            print("multiplier", t, "trees", sum(counts), "orders", len(counts), flush=True)
            for p, n in enumerate(counts, 1):
                rows.append(dict(m=m, t=str(t), degree=p, trees=n, square_sum=str(signed)))
    dest.mkdir(exist_ok=True)
    write_csv(dest / "orders.csv", rows)
    sources = [Path(__file__), ROOT / "offgrid/tableau.py"]
    write_json(
        dest / "manifest.json",
        dict(
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={"orders.csv": file_hash(dest / "orders.csv")},
        ),
    )


if __name__ == "__main__":
    main()
