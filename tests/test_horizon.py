"""Analytical choices, exact horizon floors, tied predictions and integration."""

import numpy as np
import pytest

from scripts.horizon_scores import score, scaled, check_spring
from scripts.horizon_contrasts import panel
from scripts.pause_transfer import problems


def test_bound_is_sharp_and_ties_select_lower():
    truth = np.array([[[-0.8, 0.4]], [[-0.2, 0.8]]])
    best = score(truth, truth)
    assert best["mass"] == pytest.approx(0.25) and best["either"] == 0
    ignore = score(np.repeat(truth[:1], 2, axis=0), truth)
    assert ignore["average"] == pytest.approx(0.125)
    assert ignore["either"] == pytest.approx(0.25)
    assert ignore["switch_miss"] == 1 and ignore["stable_miss"] == 0
    ties = score(truth * 0, truth)
    assert ties["ordinary"] == pytest.approx(0.6) and ties["longer"] == pytest.approx(
        0.35
    )
    wrong = score(truth[..., ::-1], truth)
    assert wrong["either"] == 1 and wrong["average"] == 1


def test_exact_integration_against_direct_decisions_on_evenly_spaced_goals():
    rng = np.random.default_rng(8841)
    x = np.sort(rng.normal(size=(2, 13, 2)), axis=-1)
    p = rng.normal(size=x.shape)
    p[1, 0] = 2
    z = score(p, x)
    goals = np.arange(-0.99999, 1, 2e-5)
    total = np.zeros(6)
    for j in range(x.shape[1]):

        def choose(v):
            return np.abs(v[:, j, None] - goals[:, None]).argmin(-1)

        true = choose(x)
        a, b = true != choose(p)
        switch = true[0] != true[1]
        total += [
            a.mean(),
            b.mean(),
            switch.mean(),
            (a | b).mean(),
            ((a | b) & switch).mean(),
            ((a | b) & ~switch).mean(),
        ]
    u, v, m, e, s, t = total / x.shape[1]
    np.testing.assert_allclose(
        [
            z["ordinary"],
            z["longer"],
            z["mass"],
            z["either"],
            z["switch_miss"],
            z["stable_miss"],
        ],
        [u, v, m, e, s / m, t / (1 - m)],
        atol=4e-5,
        rtol=0,
    )
    with pytest.raises(ValueError):
        score(p, x[..., ::-1])


@pytest.mark.parametrize("k", [0, 1, 8])
def test_direction_identity_and_no_long_outcomes_in_rate_control(k):
    for seed in (901011, 901012, 901013):
        a = problems("spring", seed, k)
        check_spring(a["truth"], a["goal"][:, 0], a["hidden"], a["query"], seed)
        pred = a["truth"][:, :, 1].copy()
        q = a["query"]
        y = scaled(pred, q)
        np.testing.assert_array_equal(y[0], pred[0])
        np.testing.assert_allclose(
            (y[1] - q[1, :, 1, :, 0]) / q[1, :, 1, :, -1],
            (y[0] - q[0, :, 1, :, 0]) / q[0, :, 1, :, -1],
        )
        pred[1] += 123
        np.testing.assert_array_equal(y, scaled(pred, q))


def test_decisions_fixed():
    comparisons = list(panel())
    assert len(comparisons) == len(set(comparisons)) == 558
