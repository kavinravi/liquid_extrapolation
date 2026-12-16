"""Count optimal subsequence coverage and check the one-clock hidden-word pairs."""

from itertools import product
from math import cos, sin

import numpy as np
from scipy.linalg import expm, logm

from scripts.compare import write_csv
from scripts.sweep_summary import OUT


def counts(q, length, reduced):
    """Histogram of greedy stopping positions on a periodic alphabet, in integers."""
    row = [1]
    for i in range(length):
        choices = q - int(reduced and i > 0)
        nxt = [0] * (len(row) + choices)
        for n, x in enumerate(row):
            for extra in range(1, choices + 1):
                nxt[n + extra] += x
        row = nxt
    return row


def depth(q, cap, rounds):
    for _ in range(rounds):
        cap -= 2 * cap // q
    return cap


def covers():
    for q, length in product((2, 3, 4, 6), (3, 4, 8, 16, 32, 64, 128)):
        for reduced in (True, False):
            mass = counts(q, length, reduced)
            total = q * (q - reduced) ** (length - 1)
            assert sum(mass) == total
            sofar = 0
            for m, w in enumerate(mass):
                sofar += w
                if m < length:
                    continue
                if reduced:
                    assert (2 * sofar >= total) == (2 * m >= q * length)
                yield dict(
                    q=q,
                    length=length,
                    reduced=reduced,
                    cap=m,
                    covered=sofar,
                    total=total,
                    fraction=sofar / total,
                    min_orders=(total + sofar - 1) // sofar,
                )


def pair(word, damped):
    """Steps in physical coordinates with a unit clock, operator norm bound 1.05."""
    d = len(word) + 1 - damped
    matrices = []
    for choice in (-1, 1):
        a = np.tile(np.eye(d), (3, 1, 1))
        for j, letter in enumerate(reversed(word)):
            if damped:
                if j == d - 1:
                    a[letter, j, j] -= 0.1 * (choice == 1)
                else:
                    a[letter, j + 1, j] = 0.1
            else:
                t = 0.8 / (d - 1) * (choice if j == d - 2 else 1)
                cols = a[letter, :, j : j + 2]
                cols[:] = cols @ [[cos(t), -sin(t)], [sin(t), cos(t)]]
        matrices.append(0.7 * a if damped else a)
    return np.stack(matrices)


def witnesses():
    for damped in (False, True):
        length = 3 + int(damped)
        words = np.array(list(product(range(3), repeat=length)))
        for i, w in enumerate(words):
            steps = pair(w, damped)
            gen = logm(steps)
            assert np.isrealobj(gen)
            norm = np.linalg.norm(gen, ord=2, axis=(-2, -1)).max()
            diss = np.linalg.eigvalsh((gen + gen.swapaxes(-2, -1)) / 2)
            assert norm < 1.05 and diss.max() < 1e-12 and (damped or diss.min() > -1e-12)
            np.testing.assert_allclose(expm(gen), steps, atol=1e-13, rtol=0)
            # Check all possible length-L orders, and all shorter prefixes in reverse.
            v = np.zeros((2, len(words), 4))
            v[:, :, 0] = 1
            for c in words.T[::-1]:
                np.testing.assert_array_equal(v[0], v[1])
                v = (steps[:, c] @ v[..., None])[..., 0]
            gaps = v[1] - v[0]
            np.testing.assert_array_equal(np.argwhere(gaps != 0), [[i, 3]])
            expected = 0.07**4 if damped else 2 * sin(0.8 / 3) ** 3
            np.testing.assert_allclose(abs(gaps[i, 3]), expected, rtol=1e-12)
            yield dict(
                damped=damped,
                word="".join("ABC"[j] for j in w),
                norm=norm,
                largest_symmetric=diss.max(),
                attempts=len(words),
                gap=abs(gaps[i, 3]),
                visible=int(np.count_nonzero(gaps)),
            )


if __name__ == "__main__":
    rows = list(covers())
    pairs = list(witnesses())
    write_csv(OUT / "switch_coverage.csv", rows)
    write_csv(OUT / "switch_clock.csv", pairs)
    print(
        len(rows),
        "coverage counts",
        len(pairs),
        "pairs",
        sum(p["attempts"] for p in pairs),
        "queries",
    )
