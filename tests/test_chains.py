from collections import Counter

import numpy as np
import pytest
import torch
from scipy.linalg import expm

from chains import TASK_NAMES, hold, simulate, installed
from harness import TASKS
from harness.plan import assignment
from harness.tasks import validate_bank
from observables import rates
from scripts.response_rule import LAGS, SIZE, choose, response


def test_analytic_cascade_matches_augmented_system():
    rng = np.random.default_rng(13)
    a = rng.normal(size=(3, 11))
    mat = np.array([[-1, 0, 0, 1], [1, -1, 0, 0], [0, 1, -1, 0], [0, 0, 0, 0]])
    dt = rng.uniform(0.1, 0.67, 11)
    u = rng.normal(size=11)
    test = hold(a, u, dt, 3.6)
    for i in range(11):
        z = expm(mat * 3.6 * dt[i]) @ np.r_[a[:, i], u[i]]
        np.testing.assert_allclose(test[:, i], z[:3], atol=1e-13)


@pytest.mark.parametrize("task", TASK_NAMES)
def test_banks_and_subdivision(task):
    with installed():
        t = TASKS[task]
        bank = t.batches(32, 8, 32)
        validate_bank(t, bank)
        for k in ("equal", "uneven"):
            torch.testing.assert_close(
                bank[k][1][:, 1::2], bank["longer"][1], atol=3e-7, rtol=2e-6
            )


def test_hidden_reset_and_exact_lag_formula():
    drive = np.array([[1.0, 1.0, -1.0]])
    dt = 0.25 * np.ones_like(drive)

    def path(v):
        return simulate("lag", v, 32, drive, None, dt)[1].numpy().ravel()

    keep, half, reset = map(path, ("keep100", "half", "reset100"))
    np.testing.assert_array_equal(keep[:2], reset[:2])
    np.testing.assert_allclose((keep + reset) / 2, half, atol=1e-7)
    assert keep[-1] != reset[-1]
    p = np.exp(-rates(32)[1] * 0.25)
    for v, d in [("keep100", 1), ("keep85", 0.85), ("keep75", 0.75)]:
        w = path(v)
        z = 1 - p**4
        expected = -1 + p * (w[1] + 1) + (2 * d - 1) * p * (1 - p) * (z + 1)
        assert w[2] == pytest.approx(expected, abs=2e-7)


def test_equal_interval_impulse_coefficients():
    p = np.array([0.3, np.sqrt(2) - 1, 0.5, 0.65, 0.8])
    dt = np.repeat((-np.log(p) / rates(32)[1])[:, None], 2, axis=1)
    commands = np.tile([1.0, 0.0], (len(p), 1))
    for view, q in (("keep100", 1), ("half", 0.5), ("reset100", 0)):
        _, y = simulate("lag", view, 32, commands, None, dt)
        a, b = y.numpy()[:, :, 0].T
        np.testing.assert_allclose(a, (1 - p) ** 2, rtol=2e-7)
        np.testing.assert_allclose(b / a, 2 * p - p**2 + 2 * q * p**2, rtol=2e-7)


def test_training_rule_has_fixed_cutoffs_and_lag_index():
    rng = np.random.default_rng(1)
    u = rng.normal(size=(SIZE, 24))
    x = torch.from_numpy(np.stack((u * 0, u, u * 0 + 0.2), -1))
    y = u.copy()
    y[:, 1:] += 2 * u[:, :-1]
    y[:, 2:] -= 0.12 * u[:, :-2]
    h = response(x, torch.from_numpy(y[:, :, None]))
    assert choose(h) == "liquid"
    np.testing.assert_allclose(h, np.r_[1, 2, -0.12, np.zeros(LAGS - 3)], atol=1e-12)
    h[2] = -0.21
    assert choose(h) == "swiglu"
    h[2] = 0
    h[1] = 1.25 * h[0]
    assert choose(h) == "swiglu"
    with pytest.raises(ValueError):
        choose(h[:-1])


@pytest.mark.parametrize("first", [96985, 106189])
def test_confirmatory_tasks_are_balanced(first):
    assert len(TASK_NAMES) == 18
    c = Counter(
        assignment(t, s, 4) for t in TASK_NAMES for s in range(first, first + 16)
    )
    assert c == {i: 72 for i in range(4)}


def test_irregular_population_lag_ratio_from_independent_moments():
    from scripts.response_identity import impulse

    for seed in (32, 96985, 106193):
        b = rates(seed)[1]

        def moment(k):
            return (np.exp(-0.175 * k * b) - np.exp(-0.325 * k * b)) / (0.15 * k * b)

        p = moment(1)
        gap = p - moment(2)
        for view, d, q in (
            ("keep100", 1, 1),
            ("half", 1, 0.5),
            ("reset100", 1, 0),
            ("keep75", 0.75, 1),
            ("keep95", 0.95, 1),
        ):
            c = 2 * d - 1
            h0 = 1 - p - c * gap
            h1 = h0 * (1 - h0) + q * c * (1 + c) * gap**2
            h = impulse("responsecurve_lag_" + view, seed)
            np.testing.assert_allclose(h[:2], [h0, h1], atol=2e-14, rtol=0)


@pytest.mark.parametrize("law", ["spring", "exchange", "lag"])
def test_averaged_schedule_matches_quadrature_over_random_holds(law):
    from scripts.response_identity import impulse
    from plants import advance, coefficients

    nodes, weight = np.polynomial.legendre.leggauss(12)
    dt = 0.25 + 0.075 * np.tile(nodes, 2)
    prob = np.tile(weight / 4, 2)
    mode = np.repeat([0, 1], 12)
    y = z = 0.0
    step = []
    for _ in range(LAGS):
        y, z = (
            prob @ v
            for v in advance(law, y, z, 1.0, mode, dt, *coefficients(law, 71327))
        )
        step.append(y)
    h = impulse(f"schedule_{law}_hidden", 71327)
    np.testing.assert_allclose(h.cumsum(), step, atol=2e-14, rtol=0)


def test_average_chain_step_matches_integrated_three_stage_cascade():
    from scripts.response_identity import impulse

    seed = 96985
    k = np.random.default_rng([89502, seed]).uniform(2, 4)
    nodes, weight = np.polynomial.legendre.leggauss(12)
    dt = 0.25 + 0.075 * nodes
    state = np.zeros((3, 1))
    stages = []
    for _ in range(LAGS):
        state = hold(state, np.ones_like(dt), dt, k) @ (weight / 2)[:, None]
        stages.append(state[:, 0])
    x, y, z = np.array(stages).T
    reset = impulse("responsecurve_chain_reset", seed)
    np.testing.assert_allclose(
        reset, y[0] * (1 - y[0]) ** np.arange(LAGS), rtol=0, atol=2e-14
    )
    for view, target in (
        ("first", x),
        ("second", y),
        ("third", z),
        ("average", (x + z) / 2),
        ("difference", y - z),
    ):
        h = impulse("responsecurve_chain_" + view, seed)
        np.testing.assert_allclose(h.cumsum(), target, atol=2e-14, rtol=0)
