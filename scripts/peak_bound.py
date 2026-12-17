"""Independent finite checks of the long-pulse memory bound."""

from fractions import Fraction
from itertools import groupby, product
from math import factorial, sqrt

import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT


def error(n, d):
    """Best squared error at n equally spaced points with at most d cuts."""
    require(n >= 2 and d >= 0, "Bad grid")
    k = min(d + 1, n)
    q, r = divmod(n, k)

    def ss(m):
        return m * (m * m - 1)

    return Fraction((k - r) * ss(q) + r * ss(q + 1), 12 * n * (n - 1) ** 2)


def signatures(writes, d):
    """Overwrite each selected state by a distinct symbol for the writing level."""
    n = len(writes)
    for j in range(n):
        state = [-1] * d
        for i in [0] * (n - j - 1) + list(range(j, -1, -1)):
            for k in range(d):
                if writes[i] & (1 << k):
                    state[k] = i
        yield tuple(state)


def exhaustive(n, d):
    """Try every write pattern, even ones not induced by a threshold."""
    best = None
    count = 0
    for writes in product(range(1 << d), repeat=n):
        keys = list(signatures(writes, d))
        blocks = [len(list(g)) for _, g in groupby(keys)]
        require(len(blocks) == len(set(keys)) <= d + 1, "Unaccounted state change")
        cost = Fraction()
        for v in set(keys):
            ids = [i for i, a in enumerate(keys) if v == a]
            mean = Fraction(sum(ids), len(ids))
            cost += sum((i - mean) ** 2 for i in ids)
        cost /= n * (n - 1) ** 2
        best = cost if best is None else min(cost, best)
        count += 1
    require(best == error(n, d), "Grid bound is not sharp")
    return count


def liquid(n, repeats, dt=1.0):
    """One normalized state. Raw liquid parameters are c=x/2+.25, a=2 and b=-.5."""
    h = np.zeros(n)
    grid = np.linspace(0.0, 1.0, n)
    for j in range(n - 1, -1, -1):
        # Decreasing staircase for every maximum in parallel. Leading zeros do nothing.
        u = np.maximum(grid[j] - h[j:], 0)
        k = np.exp(-0.5 * dt * repeats)
        h[j:] += u - u * k / (1 + 2 * u * (1 - k))
    return h


def repeats(delta):
    """Least R with (1-delta)^R <= delta, checked entirely by integer arithmetic."""
    require(
        isinstance(delta, Fraction) and 0 < delta < 1, "Require a rational resolution"
    )
    low, r = 0, 1
    while (1 - delta) ** r > delta:
        low, r = r, r * 2
    while r > low + 1:
        m = (low + r) // 2
        if (1 - delta) ** m > delta:
            low = m
        else:
            r = m
    require(
        (1 - delta) ** r <= delta < (1 - delta) ** (r - 1),
        "Incorrect integer threshold",
    )
    return r


def witness(moves, delta):
    """Rows are increasing grid values, columns are independent memory coordinates."""
    n, d = moves.shape
    require(
        n == d + 2 and np.min(moves) >= 0 and np.max(moves) <= 1,
        "Bad write probabilities",
    )
    active = moves > delta
    new = active[1:] & ~np.logical_or.accumulate(active[:-1], axis=0)
    require(np.max(new.sum(axis=0)) <= 1, "A coordinate can cross only once")
    return 1 + int(np.flatnonzero(~new.any(axis=1))[0])


def finite():
    cases = []
    for d, den in [
        (1, 8),
        (4, 16),
        (8, 32),
        (16, 64),
        (32, 128),
        (64, 256),
        (128, 512),
    ]:
        delta = Fraction(1, den)
        r = repeats(delta)
        separation = Fraction(1, d + 1)
        # t=16 and rate_floor=.5 give exp(-8). Bound it from above using 40 series terms.
        liquid_bound = 1 / sum(Fraction(8**i, factorial(i)) for i in range(41))
        noisy = separation / 2
        stable = (separation - 2 * delta) / 2
        require(
            liquid_bound + delta / 2 < noisy and liquid_bound < stable,
            "Insufficient margin",
        )
        cases.append(
            dict(
                registers=d,
                delta=str(delta),
                repetitions=r,
                first_level_pairs=d + 1,
                events=1 + (d + 1) * r,
                lipschitz_two_lower=float(stable),
                perturbed_lower=float(noisy),
                cell_upper=float(liquid_bound),
                perturbed_cell_upper=float(liquid_bound + delta / 2),
            )
        )
    return cases


def main():
    print(
        "Exhaustive masks", sum(exhaustive(n, d) for n, d in [(4, 1), (5, 2), (4, 3)])
    )
    table = []
    for d in (0, 1, 2, 4, 8, 16, 32, 64, 128):
        n = 2 * (d + 1)
        optimum = error(n, d)
        for r in (1, 2, 4, 8, 16, 32):
            u = np.linspace(0.0, 1.0, n) - liquid(n, r)
            cert = 1 / sum(Fraction(r, 2) ** j / factorial(j) for j in range(41))
            require(
                np.min(u) >= -1e-15 and np.max(u) <= float(cert), "Single cell failed"
            )
            table.append(
                dict(
                    registers=d,
                    points=n,
                    passes=r,
                    pulses=n * r,
                    all_sequences_minimax=float(Fraction(1, 2 * (d + 1))),
                    mse=str(optimum),
                    rms_bound=sqrt(optimum),
                    cell_rms=float(np.mean(u * u) ** 0.5),
                    cell_max=float(np.max(u)),
                    cell_certificate=float(cert),
                    below_limit=int(cert * cert < optimum),
                )
            )
    write_csv(OUT / "peak_bound.csv", table)
    write_csv(OUT / "peak_finite.csv", finite())


if __name__ == "__main__":
    main()
