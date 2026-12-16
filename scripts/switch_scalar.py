"""Check sharp examples for partial resets via independent moments and matrix exponentials."""

from math import factorial, prod

import numpy as np
from scipy.linalg import expm

from motifs.laws import chain
from scripts.compare import write_csv
from scripts.sweep_summary import OUT


def rotation_pair(d, k):
    """Rows of each individual output map are orthonormal in its own coordinates."""
    if d % 2 or not 1 <= k < d:
        raise ValueError("Need even dimension and a proper observed subspace")
    rates = np.arange(1, d + 1)
    signs = np.array([(-1) ** (d - i) for i in rates])
    den = [prod(i * i - j * j for j in range(1, d + 1) if j != i) for i in range(1, d + 1)]
    a = np.sqrt(1 / np.abs(np.array(den, dtype=float)))
    b = np.kron(np.diag(rates / d), [[0, -1], [1, 0]])
    v = np.kron(a / np.linalg.norm(a), [1, 0])
    z = np.kron(a * signs / rates, [0, 1])
    z /= np.linalg.norm(z)
    powers = [v]
    for _ in range(k - 1):
        powers.append(b @ powers[-1])
    p = np.linalg.qr(np.column_stack(powers))[0].T * np.sqrt(2)
    # Clearing the common denominator verifies the cancellation with integers.
    assert all(factorial(2 * d) % w == 0 for w in den)
    for j in range(d):
        moment = sum(i ** (2 * j) * (factorial(2 * d) // w) for i, w in enumerate(den, 1))
        assert moment == (factorial(2 * d) if j == d - 1 else 0)
    return b, z, p, signs.repeat(2)


def coefficient(b, z, p, degree, t):
    """Sum the Taylor tail directly to avoid subtracting nearly equal responses."""
    v = np.linalg.matrix_power(b, degree) @ z / factorial(degree)
    result = p @ v
    for j in range(degree + 1, degree + 32):
        v = b @ v * (t / j)
        result += p @ v
    return result


def examples():
    for d in (2, 4, 6, 8):
        for k in range(1, d):
            b, z, p, sign = rotation_pair(d, k)
            n = 2 * d - k
            for side in (-1, 1):
                alone = p[:, sign == side]
                np.testing.assert_allclose(alone @ alone.T, np.eye(k), atol=2e-12)
            v = z
            previous = []
            for _ in range(n):
                previous.append(np.linalg.norm(p @ v))
                v = b @ v
            peak = max(previous)
            lead = np.linalg.norm(p @ v)
            assert peak < 1e-12 and lead > 1e-7
            probe = coefficient(b, z, p, n, 1.0)
            np.testing.assert_allclose(p @ expm(b) @ z, probe, atol=3e-12)
            for h in (1, 4, 16, 256, 65536):
                ratio = np.linalg.norm(coefficient(b, z, p, n, 1 / h))
                yield dict(
                    d=d,
                    k=k,
                    degree=n,
                    largest_earlier=peak,
                    first=lead,
                    horizon=h,
                    signal=ratio * h ** (-n),
                    scaled=ratio,
                    limit=lead / factorial(n),
                    probe=np.linalg.norm(probe),
                )


def return_gap(d, k, damped):
    """Use alternating edges, verify the first visible derivative and the return path."""
    if not 1 <= k <= d or (not damped and k == d):
        raise ValueError("Invalid observed rank")
    path = ("AB" * d)[: d - 1 + damped]
    degree = [a % 2 for a in (*range(len(path)), *range(d - 2, k - 2, -1))]
    steps = degree if damped else degree[: d - 1] + degree[d:]
    left, right = [
        chain(path[::-1], damped, [1.0] * (len(path) - 1) + [last]) for last in (0.0, 1.0)
    ]
    pair = np.block([[left, np.zeros_like(left)], [right - left, right]])[:2]
    y = np.eye(2 * d)[0]
    # Sum squared product moments over every binary word of each length.
    gram = np.outer(y, y)
    for _ in degree:
        assert gram.diagonal()[d : d + k].sum() == 0
        gram = (pair @ gram @ pair.swapaxes(1, 2)).sum(0)
    assert gram[d + k - 1, d + k - 1] == 1
    t = 1 / len(steps)
    for i in steps:
        y = expm(pair[i] * t) @ y
    diff = abs(y[d + k - 1])
    exact = np.sin(t) ** (len(steps) - 1) * (-np.expm1(-t) if damped else 2 * np.sin(t / 2) ** 2)
    np.testing.assert_allclose(diff, exact, rtol=1e-12, atol=0)
    return len(degree), exact


if __name__ == "__main__":
    rows = list(examples())
    write_csv(OUT / "switch_partial.csv", rows)
    print(
        len(rows), "checks", max(r["largest_earlier"] for r in rows), min(r["first"] for r in rows)
    )
    for r in rows:
        if r["horizon"] == 65536:
            print(r["d"], r["k"], r["degree"], r["scaled"] / r["limit"], r["probe"])
