import numpy as np
import pytest

from scripts.horizon_order import check_order
from scripts.horizon_scores import score


def test_restore_known_order_and_verify_its_original_error():
    y = np.array([[[-0.8, 0.4]], [[-0.2, 0.8]]])
    p = y.copy()
    p[0] = p[0, :, ::-1]
    original = score(p, y)
    r = check_order(p, y, original)
    assert r["inverted_short"] == 1 and r["inverted_long"] == 0
    assert r["original"] == 1 and r["either"] == 0
    with pytest.raises(AssertionError):
        check_order(p, y, original | dict(ordinary=0))
    with pytest.raises(ValueError):
        check_order(p * 0, y, original)
