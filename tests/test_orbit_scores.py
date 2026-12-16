import numpy as np

from scripts.orbit_scores import decompose


def test_pooled_loss_and_recovery():
    a, b = np.array([[3.0, -1.0], [1.0, 1.0]]), np.array([[1.0, 3.0], [3.0, 5.0]])
    center = (a + b) / 2
    shared = decompose(a, b, center + 1, center + 1)
    assert shared["midpoint_mse"] == 1
    assert shared["mse"] == 3.5 and shared["floor_if_shared"] == 2.5
    assert shared["alignment"] == shared["prediction_gap_mse"] == 0
    perfect = decompose(a, b, a, b)
    assert perfect["mse"] == 0 and perfect["alignment"] == perfect["floor_if_shared"]
    swapped = decompose(a, b, b, a)
    assert swapped["mse"] == 4 * swapped["floor_if_shared"] == swapped["mismatch_mse"]
