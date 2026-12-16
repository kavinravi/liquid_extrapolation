from collections import Counter
from itertools import product, pairwise

import numpy as np
import pytest
from scipy.linalg import expm

from scripts.switch_orders import (
    COMMANDS,
    ORDERS,
    PROBES,
    bounds,
    contains,
    letters,
    pair,
    reduced,
    training_rms,
    transitions,
)


@pytest.mark.parametrize("q,n", [(2, 6), (3, 4), (4, 2), (4, 3)])
def test_shortest(q, n):
    alphabet = "ABCD"[:q]
    words = list(reduced(alphabet, n))
    length = 1 + (q - 1) * n
    assert all(contains((alphabet * n)[:length], p) for p in words)
    # Shorter candidates can be extended. Repeated neighbors add no reduced words.
    assert not any(all(contains(o, p) for p in words) for o in reduced(alphabet, length - 1))


def test_matched_templates():
    def missing(o, k):
        return {w for w in reduced(COMMANDS, k) if not contains(o, w)}

    a, b, c = ORDERS.values()
    for order in (a, b, c):
        assert order[0] == "A" and order[-1] == "C"
        assert Counter(order) == Counter("AAABBBCCC")
        assert Counter(pairwise(order)) == Counter(pairwise(a))
    assert not missing(a, 2) and missing(a, 3) == {"CAB"}
    assert not missing(b, 3) and missing(b, 4) == {"CABA", "CACA", "CBCA"}
    assert not missing(c, 4)


@pytest.mark.parametrize("damped", [False, True])
def test_sensor_moments(damped):
    models = pair(PROBES[int(damped)], damped, 0.83)
    t, _ = np.polynomial.legendre.leggauss(2)
    t = (1.15 + 0.85 * t) / 2
    direct = []
    for gen in models:
        steps = np.array([[expm(s * g) for s in t] for g in gen])
        np.testing.assert_allclose(steps, transitions(gen, np.arange(3)[:, None], t), atol=1e-14)
        direct.append(steps)
    for order in ORDERS.values():
        sensors = []
        for steps in direct:
            grid = np.array(list(product(range(2), repeat=len(order))))
            y = np.broadcast_to(np.eye(4)[0], (len(grid), 4))
            for i, a in reversed(list(enumerate(letters(order)))):
                y = np.einsum("nij,nj->ni", steps[a, grid[:, i]], y)
            sensors.append(y)
        rms = np.sqrt(np.mean(np.sum((sensors[1] - sensors[0]) ** 2, axis=1)))
        assert rms == pytest.approx(training_rms(order, models, 2), abs=2e-15)
        assert training_rms(order, models, 16) == pytest.approx(
            training_rms(order, models, 24), abs=2e-15
        )


def test_all_visible_patterns_and_sharp_powers():
    rows = list(bounds())
    assert len(rows) == 204
    for order, pattern in product(ORDERS.values(), PROBES):
        seq = [r for r in rows if r["order"] == order and r["pattern"] == pattern]
        assert len(seq) == 17 and len({r["probe"] for r in seq}) == 1
        if contains(order, pattern):
            assert seq[-1]["train"] * 2 ** len(pattern) == pytest.approx(seq[-2]["train"], rel=2e-5)
        else:
            assert max(r["train"] for r in seq) == 0
