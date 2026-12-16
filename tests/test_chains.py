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
