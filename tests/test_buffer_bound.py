"""Check both the sharp construction and the matrix-independent bound directly on words."""

from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from scripts.buffer_bound import calculate, fluid, minimax, order, words


def recurrence(job, gates, targets, h):
    for v in job:
        h = gates[v] * h + (1 - gates[v]) * targets[v]
    return h


@pytest.mark.parametrize("k", range(6))
@pytest.mark.parametrize("n", [0, 1, 11, 64])
def test_optimal_gate(k, n):
    a, b = words(k, n)
    assert sorted(a) == sorted(b) and len(a) == (
        2 * (n + 1) if k == 0 else 3 * 2**k + 4 * n
    )
    first = F(1, 4) if k else F(1, 2)
    assert fluid(a) == F(1, 2)
    assert fluid(a) - fluid(b) == (F(1, 4 << k) if k else F(1, 2))
    z, low, high = order(k, n)
    gates = {v: z if abs(v) == first else F(1) for v in a}
    targets = {v: int(v > 0) for v in a}
    assert (
        abs(
            recurrence(a, gates, targets, F(1, 4))
            - recurrence(b, gates, targets, F(1, 4))
        )
        == low
    )
    assert 0 < low <= high <= low * (1 + F(1, 10**14))
    rng = np.random.default_rng(3478)
    h = rng.random(128)
    r = {v: rng.random(128) for v in a}
    p = {v: rng.random(128) for v in a}
    assert (
        np.max(np.abs(recurrence(a, r, p, h) - recurrence(b, r, p, h)))
        <= float(high) + 1e-14
    )

    def gain(x):
        return (
            x ** (2 * n) * (1 - x) ** 2 * np.prod([1 - x ** (2 << j) for j in range(k)])
        )

    opt = minimize_scalar(
        lambda x: -gain(x), bounds=(0, 1), method="bounded", options={"xatol": 1e-12}
    )
    assert opt.success and abs(gain(opt.x) / float(low) - 1) < 1e-7


def test_sharp_all_binary_words():
    # Only a service-first pair leaves unserved work. Every such event has one sign.
    for m in range(1, 8):
        a = F(m - 1, m)
        r = F(1, 2)
        sep = a ** (2 * (m - 1)) * (1 - a) ** 2
        g = {r: a, -r: a}
        v = {r: 1, -r: 0}
        origin = recurrence([r, -r] * m, g, v, F(0))
        for perturb, gain in product([0, sep / 4, sep], [1, 7, 400]):
            error = minimax(r, sep, perturb, gain)

            def decode(z):
                if 2 * perturb >= sep:
                    return r / 2
                return min(r, max(0, r / 2 + gain * (z - origin - sep / 2)))

            worst = 0
            for bits in product([0, 1], repeat=m):
                w = [q for bit in bits for q in ((-r, r) if bit else (r, -r))]
                h = recurrence(w, g, v, F(0))
                for z in (h - perturb, h + perturb):
                    worst = max(worst, abs(decode(z) - fluid(w)))
            assert worst == error


def test_rows():
    data = calculate()
    assert len(data) == 49
    assert all(0 < r["lower"] < r["upper"] < 1 for r in data)
    with pytest.raises(ValueError):
        order(-1, 2)
