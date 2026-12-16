import numpy as np
import pytest

from scripts.joint_information import NOISE, bracket, oracle, panel


@pytest.mark.parametrize(
    "c,d", [(0, 1.2), (0.2, 0), (0.5, 2.2), (1.33, 0.362), (3.0, 3.0), (8.0, 7.1)]
)
def test_one_quartet_has_exact_bayes_risk(c, d):
    a = np.array([0.0])
    b = a + 2 * c * NOISE
    v = a + d * NOISE
    exact = oracle(a, b, v)
    lo, hi = bracket(a, b, v, 16)
    assert 0 <= lo <= exact["late"] <= hi <= 0.5
    assert exact["either"] >= max(exact["early"], exact["late"]) - 1e-12


def test_hidden_order_reverses_all_labels_and_cancels():
    a = np.array([0.0, 0.1])
    lo, hi = bracket(a, a[::-1], np.array([0.01, 0.01]), 12)
    assert 0.49 < lo < hi == 0.5
    assert oracle(a, a[::-1], np.array([0.01, 0.01]))["late"] < 0.03


def test_finite_panel_matches_all_three_generators():
    for kind in ("usual", "shift", "novel"):
        q = panel(131480, kind, 20)
        assert q.shape == (4, 20, 5)
        assert (q[:, :, 0] < q[:, :, 1]).all()
        assert (q[:, :, 2] > 0).all()


def test_reject_invalid_grid_or_variates():
    x = np.ones(2)
    with pytest.raises(ValueError):
        bracket(x, x, x, 3)
    with pytest.raises(ValueError):
        bracket(x, x, -x, 10)
