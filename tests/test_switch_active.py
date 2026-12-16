from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm

from motifs import physical, system
from scripts.switch_active import BOUND, explore, recover


def experiment(rates, sensor, tau, skew, root):
    steps = expm(rates * tau)
    calls = []

    def ask(word, x):
        np.testing.assert_allclose(x @ x.T, 4 * np.eye(len(x)), atol=1e-11)
        calls.extend([word] * len(x))
        y = sensor
        for a in word[::-1]:
            y = steps[a] @ y
        return x @ y

    data, words = explore(ask, tau, skew, root)
    fit = recover(data, tau, skew, root, tol=1e-9)
    assert len(calls) <= (22 if skew else 52)
    assert all(len(root) <= len(w) <= 4 - int(skew) + len(root) for w in calls)
    assert not root or all(w[-1:] == root for w in calls)
    for j, w in enumerate(words):
        assert calls.count((2,) + w) == (3 - j if skew else 4)
    return fit, data, words


@pytest.mark.parametrize(
    "skew,law", [(True, "plus"), (True, "rotation"), (False, "lossy"), (False, "decay")]
)
def test_query_count_and_timing_interpolation(skew, law):
    rates, g = physical(system(57516, law))
    for root in ((), (0,), (2,)):
        fit, data, words = experiment(rates, g, 0.9, skew, root)
        assert len(words) == 4
        np.testing.assert_allclose(fit["sensor"], g, atol=1e-7)
        np.testing.assert_allclose(fit["rates"], rates, atol=2e-7)
        np.testing.assert_allclose(data["basis"].T @ data["basis"], np.eye(4), atol=1e-13)
        if skew:
            for cols in data["output"]:
                np.testing.assert_allclose(cols.T @ cols, np.eye(4), atol=1e-12)
        for word in product(range(3), repeat=2):
            found, truth = fit["sensor"], g
            for i, t in zip(word, (0.029, 3.147)):
                found = expm(t * fit["rates"][i]) @ found
                truth = expm(t * rates[i]) @ truth
            np.testing.assert_allclose(found, truth, atol=5e-7)


@pytest.mark.parametrize("skew", [False, True])
def test_rank_loss_and_unobserved_directions(skew):
    rates, g = physical(system(57517, "plus"))
    basis = system(57517, "plus")[0]
    for rank in range(1, 5):
        proj = basis[:, :rank] @ basis[:, :rank].T
        a = proj @ rates @ proj
        fit, _, words = experiment(a, g, 0.58, skew, ())
        assert len(words) == rank
        np.testing.assert_allclose((fit["rates"] - a) @ proj, 0, atol=1e-6)
    fit, _, words = experiment(rates, g * 0, 0.58, skew, ())
    assert not words
    np.testing.assert_array_equal(fit["sensor"], np.zeros(4))


@pytest.mark.parametrize("skew", [True, False])
def test_small_residuals_and_bad_response(skew):
    a, g = physical(system(57516, "plus"))
    for scale in (1e-3, 1e-6, 1e-10):
        slow = a.copy()
        slow[1] *= scale
        fit, _, _ = experiment(slow, g, 1, skew, ())
        for i in (1, 0, 2):
            g0 = expm(slow[i] * 1.8) @ g
            y = expm(fit["rates"][i] * 1.8) @ g
            np.testing.assert_allclose(y, g0, atol=1e-7)
    with pytest.raises(ValueError, match="Clock"):
        explore(None, np.pi / 2 / BOUND, skew)
    with pytest.raises(ValueError, match="Invalid response"):
        explore(lambda w, x: np.full(len(x), np.nan), 0.5, skew)
