import numpy as np
import pytest

from scripts.stick_mechanism import measured, means


def test_oracle_swap():
    y = np.r_[1.0, -1.0, 0.4, -0.2]
    p = y.reshape(2, 2)[:, ::-1].ravel()
    same = measured(y, y, y, True)
    assert same["crossed"] == 1 and same["to_other"] == pytest.approx(0.6)
    assert measured(y, y, y, False)["crossed"] == 0
    other = measured(y, p, y, True)
    assert other["to_self"] == other["original_gap"]
    assert other["to_other"] == 0 and other["bias"] == 0
    assert other["contrast"] == pytest.approx(0.6)
    assert other["crossed"] == 0
    (avg,) = means(
        [dict(device="a", seed=i, **r) for i, r in enumerate((same, other))], ["device"]
    )
    assert avg["crossed"] == 0.5 and avg["n"] == 2
