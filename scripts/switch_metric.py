"""Check the scaled commutator on colored chains, including badly separated rates."""

from itertools import combinations, product

import numpy as np

from scripts.compare import write_csv
from scripts.sweep_summary import OUT


def matrices(word, rates):
    d = len(word) + 1
    a = np.zeros((max(word) + 1, d, d))
    for i, (j, w) in enumerate(zip(word, rates, strict=True)):
        a[j, i + 1, i] = w
        a[j, i, i + 1] = -w
    return a


def system(word, rates, last):
    """The columns are the scaled off-diagonal entries and successive diagonal differences."""
    a = matrices(word, rates)
    d = a.shape[-1]
    scales = np.cumprod(np.r_[1.0, rates])
    cols = []
    for i, j in combinations(range(d), 2):
        m = np.zeros((d, d))
        m[i, j] = m[j, i] = 1 / scales[j]
        cols.append(m)
    for i in range(d - 2 + int(last)):
        v = np.zeros(d)
        v[i + 1 :] = 1 / (scales[i + 1] * rates[i])
        cols.append(np.diag(v))
    x = np.stack(cols)
    comm = a[:, None] @ x - x @ a[:, None]
    rows = [comm[:, :, i, j] * scales[j] for j in range(d - 1) for i in range(j + 1)]
    if last:
        rows.append(comm[word[-1], :, d - 2, d - 1][None] * scales[-1])
    return np.vstack(rows)


def examples():
    rng = np.random.default_rng(58215)
    for d in range(2, 10):
        for w in product(range(3), repeat=d - 1):
            if any(a == b for a, b in zip(w, w[1:])):
                continue
            for label, rates in (
                ("unit", np.ones(d - 1)),
                ("unequal", 10 ** rng.uniform(-10, 0, d - 1)),
                ("alternating", np.where(np.arange(d - 1) % 2, 1e-10, 1.0)),
            ):
                row = dict(
                    d=d, word="".join("ABC"[a] for a in w), design=label, product=np.prod(rates)
                )
                for key, last in (("partial", False), ("complete", True)):
                    x = system(w, rates, last)
                    sv = np.linalg.svd(x, compute_uv=False)
                    assert len(sv) == x.shape[1] and sv[-1] > 1e-6
                    row[key + "_min"], row[key + "_max"] = sv[-1], sv[0]
                yield row


if __name__ == "__main__":
    rows = list(examples())
    assert len(rows) == 3 * 3 * (2**8 - 1)
    write_csv(OUT / "switch_metric.csv", rows)
