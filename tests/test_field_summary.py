"""Check conditional weights independently of the original magnetic responses."""

import numpy as np
import pytest
from scripts.field_summary import group_errors, separate, weights


def test_group_weights():
    pair = weights([1, 4, None, 4]), weights([1, 4, 4, 4, None])
    np.testing.assert_array_equal(pair[0], [0.5, 0.25, 0, 0.25])
    result = group_errors(
        pair, np.array([1, 4, 999, 16]), np.array([0, -1, 1, -1, -91]), np.ones(5)
    )
    assert result["separate_rmse"] == pytest.approx(np.sqrt(5.5))
    assert result["separate_wrong"] == pytest.approx(0.25 + 1 / 3)
    assert result["separate_terminal"] == pytest.approx(np.sqrt(0.5 + 4 / 3))
    with pytest.raises(ValueError):
        weights([None])
    with pytest.raises(ValueError):
        group_errors(pair, np.ones(5), np.zeros(5), np.ones(5))


def test_fixed_partition():
    assert separate("3C92") is None
    for name, n, k in (
        ("3C95", 114, 98),
        ("FEC007", 42, 34),
        ("FEC014", 95, 62),
        ("T37", 45, 37),
    ):
        a, b = separate(name)
        assert np.count_nonzero(a) == n and np.count_nonzero(b) == k
        assert abs(a.sum() - 1) < 1e-14 and abs(b.sum() - 1) < 1e-14
