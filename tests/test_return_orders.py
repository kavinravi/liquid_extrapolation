"""Cross-check physical trajectories and a dynamic program from state increments."""

from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from scripts.return_orders import (
    LEFT,
    RIGHT,
    L,
    R,
    N,
    SCALE,
    decision,
    proof,
    one_side,
    path,
    table,
    optimize,
)
from tests.test_return_witness import simulate


def run(panel, words):
    m = np.array([list(map(int, w)) for w in words]).T
    return simulate(panel, m, np.ones_like(m), np.full(m.shape, 0.05))[-1]


def test_paths_and_mixture():
    data = proof()
    assert data["implemented_upper"] < 3996 * 10**6
    rng = np.random.default_rng(3991)
    words = ["".join(rng.permutation(list("01" * N))) for _ in range(320)]
    words.extend(
        (data["center"], data["extreme"], *(r["order"] for r in data["outer"]))
    )
    left, right = run(LEFT, words), run(RIGHT, words)
    a, b = table(LEFT), table(RIGHT)
    for p in (F(0), F(1, 2), F(83, 100), F(1)):
        y = float(p) * left + (1 - float(p)) * right
        bounds = []
        for s in (0, 1):
            q = one_side(a, b, p, s)
            bounds.append(
                np.array([path(q, w) / (p.denominator * SCALE) for w in words])
            )
        assert np.all(bounds[0] <= y) and np.all(y <= bounds[1])
        assert np.max(bounds[1] - bounds[0]) < 1e-7
    with pytest.raises(ValueError):
        path(q, "0" * (2 * N))


def test_randomized_policy():
    p = F(1, 2)
    _, chance = decision(F((L + R), 2 * 10**9))
    assert chance == p
    for x in (0, 460, 500, 540, 541, 550, 551, 565, 566, 590, 591, 650, 651, 1000):
        y = F(R * 1000 + x * (L - R), 10**12)
        _, chance = decision(y)
        assert 0 <= chance <= 1
    # Evaluate against exact physical transitions for all decision outputs.
    props = np.linspace(0, 1, 101)
    m = np.array([0, 1, 0])
    y = [
        simulate(panel, m, np.ones(3), np.full(3, 0.325))[-1] for panel in (LEFT, RIGHT)
    ]
    best = []
    a, b = table(LEFT), table(RIGHT)
    for j in range(101):
        p = F(j, 100)
        best.append(optimize(one_side(a, b, p, 0))[0][0] / (p.denominator * SCALE))
    reports = props * y[0] + (1 - props) * y[1]
    trials = [
        decision(v + e) for e, v in product(np.linspace(-0.005, 0.005, 17), reports)
    ]
    seq = [w for w, _ in trials]
    probs = np.array([float(q) for _, q in trials])
    left, right = run(LEFT, seq), run(RIGHT, seq)
    chosen = probs * left + (1 - probs) * right
    other = probs * right + (1 - probs) * left
    score = chosen.reshape(-1, 101) * props + other.reshape(-1, 101) * (1 - props)
    assert np.max(np.array(best) - score) < 0.003996
