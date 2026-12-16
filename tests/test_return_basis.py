"""Direct physical forecasts vs linear combinations of low-switch measurements."""

from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm

from plants import advance
from scripts.return_basis import (
    count,
    modular_check,
    queries,
    reduce_word,
    two_stage,
    words,
)


def test_size_and_rank():
    assert count(32, 2, True) == 529
    assert count(32, 2) == 5489
    for n, d, s in product(range(1, 8), (1, 2, 3), (True, False)):
        r = modular_check(n, d, s)
        q = set(queries(n, d, s))
        assert r["queries"] == len(q)
        assert q == {
            w for w in words(n) if 2 * w.count("10") + int(w[-1]) < 2 * d - int(s)
        }
        if d == 2:
            assert r["max_l1"] <= n


def test_against_continuous_cascades():
    """The argument uses no distinct-rate assumption for the upper bound."""
    rng = np.random.default_rng(287109)
    dt = 0.213
    for d, shared in product((1, 2, 3), (True, False)):
        for tie in (False, True):
            a = rng.uniform(0.4, 6, (2, d))
            if shared:
                a[1, -1] = a[0, -1]
            if tie:
                a[0, :] = a[0, -1]
            tr = [expm(dt * (np.diag(s[1:], -1) - np.diag(s))) for s in a]
            values = {"": np.ones(d)}
            for n in range(1, 10):
                values = {
                    w + str(i): t @ v
                    for w, v in values.items()
                    for i, t in enumerate(tr)
                }
                for w, v in values.items():
                    assert sum(
                        c * values[k][-1] for k, c in reduce_word(w, d, shared)
                    ) == pytest.approx(v[-1], abs=5e-14, rel=0)


@pytest.mark.parametrize("shared", [False, True])
def test_thirty_two_steps_arbitrary_levels(shared):
    rng = np.random.default_rng(27938)
    n = 32
    a0 = rng.uniform(0.4, 6, 8)
    a1 = rng.uniform(0.4, 6, 8)
    b0 = rng.uniform(1, 3.6, 8)
    b1 = b0 if shared else rng.uniform(1, 3.6, 8)
    weights = rng.dirichlet(np.ones(8))

    def run(items, u):
        y = z = np.zeros((len(items), 8))
        for t in range(len(items[0])):
            flip = np.array([w[t] == "1" for w in items])[:, None]
            y, z = advance(
                "lag",
                y,
                z,
                u[:, t, None],
                flip,
                0.13,
                np.where(flip, a1, a0),
                np.where(flip, b1, b0),
            )
        return y @ weights

    # Only measure full canonical rows. Every earlier label is a prefix.
    known = {}
    items = list(queries(n, 2, shared))
    y = z = np.zeros((len(items), 8))
    for t in range(n):
        flip = np.array([w[t] == "1" for w in items])[:, None]
        y, z = advance(
            "lag", y, z, 1, flip, 0.13, np.where(flip, a1, a0), np.where(flip, b1, b0)
        )
        known.update(
            (w[: t + 1], val) for w, val in zip(items, y @ weights, strict=True)
        )
    tests = ["01" * 16, "10" * 16] + [
        "".join(r) for r in rng.choice(["0", "1"], (126, n))
    ]
    u = rng.uniform(-1, 1, (len(tests), n))
    du = np.diff(u, axis=1, prepend=0)
    pred = []
    for w, d in zip(tests, du, strict=True):
        response = [
            sum(c * known[k] for k, c in two_stage(w[i:], shared).items())
            for i in range(n)
        ]
        pred.append(d @ response)
    np.testing.assert_allclose(pred, run(tests, u), rtol=0, atol=4e-14)
