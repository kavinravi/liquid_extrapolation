"""The full family of linear calibrations can be checked without gridding angles."""

from itertools import product
import numpy as np
import pytest

from blends import READOUTS
from scripts import wiring_contrasts as w
from scripts.wiring_export import signal, error


def bank(rng):
    a, b = rng.normal(size=(2, 512, 12, 1))
    return dict(
        longer=a, second=b, **{k: u * a + v * b for k, (u, v) in READOUTS.items()}
    )


def test_same_setting_on_both_twins():
    rng = np.random.default_rng(970404)
    goal, pred = bank(rng), bank(rng)
    target, floor = signal(goal)
    g = error(pred, goal)
    a, b = rng.normal(size=(2, 256))

    def mix(d):
        return a[:, None, None] * d["longer"].reshape(-1, 2, 12) + b[:, None, None] * d[
            "second"
        ].reshape(-1, 2, 12)

    y = mix(goal)
    p = mix(pred)
    oracle = y.mean(1, keepdims=True)
    for d, v in ((target, y), (floor, y - oracle), (g, p - y)):
        np.testing.assert_allclose(w.quadratic(d, a, b), np.square(v).mean((1, 2)))
    pred["difference"] += 0.001
    with pytest.raises(ValueError):
        error(pred, goal)


def test_mean_and_difference_can_both_pass_while_a_mixture_fails():
    # Both directions (1,+1),(1,-1) pass. Sensor two by itself fails.
    ref = np.array([[[1.0, 0.0, 1.0]]])
    pred = np.array([[[0.1, 0.0, 1.3]]])
    assert all(w.quadratic(ref - pred, 1, v) > 0 for v in (1, -1))
    r = w.margins(pred, ref)
    assert r["common"][0] == pytest.approx(-0.3)
    assert r["vulnerable"][0] == 1 and r["cap"][0] == 0


def test_changing_wiring_each_program():
    ref = np.tile([1.0, 0.0, 1.0], (1, 2, 1))
    pred = np.array([[[1.25, 0.0, 0.15], [0.15, 0.0, 1.25]]])
    q = w.margins(pred, ref)
    assert q["common"][0] == pytest.approx(0.3)
    assert q["variable"][0] == pytest.approx(-0.25)
    assert q["double"][0] == pytest.approx(-1)
    # Either order can have an adversarial counterexample.
    assert w.margins(ref, pred)["variable"][0] < 0


def test_critical_gain():
    reference = np.tile([1.0, 0.0, 1.0], (3, 2, 1))
    predicted = np.array(
        [
            [[0.5, 0, 0.5], [1.125, 0, 0.5]],
            [[0.5, 0, 0.5], [1.0, 0, 1.0]],
            [[1.0, 0, 1.0], [1.0, 0, 1.0]],
        ]
    )
    q = w.margins(predicted, reference)
    np.testing.assert_allclose(q["cap"], [2.0, np.inf, 0.0])
    assert q["double"][0] == 0 and q["variable"][0] > 0


def test_compare_symmetric_solver_and_gain_choices():
    rng = np.random.default_rng(4739)
    d = rng.normal(size=(13, 4, 3))
    exact = np.linalg.eigvalsh(d[..., [0, 1, 1, 2]].reshape(13, 4, 2, 2))[..., 0]
    np.testing.assert_allclose(w.minimum(d), exact, atol=1e-14)
    r = np.tile([5.0, 0.0, 5.0], (13, 4, 1))
    got = w.margins(r - d, r)
    grid = np.stack([np.mean(exact * v, axis=1) for v in product((1, 4), repeat=4)])
    np.testing.assert_allclose(grid.min(0) / 5, got["double"])
    with pytest.raises(ValueError):
        w.margins(d, r * 0)


def test_family_and_sign_gate():
    models = tuple("fit" + str(i) for i in range(12))
    grams = {
        k: np.tile([i + 1.0, 0.0, i + 1.0], (4, 32, 1, 1))
        for i, k in enumerate((*models, *w.FLOORS))
    }
    table = {
        (t, m, s): dict(passed=int(m != models[-1]))
        for t, m, s in product(w.NAMES, models, w.SEEDS)
    }
    cases, tests = w.analyze(grams, table, models)
    assert len(cases) == 19968 and len(tests) == 1872
    assert tests[0]["uniform"] == 1
    assert all(
        not r["direction"] for r in tests if models[-1] in (r["model"], r["control"])
    )
