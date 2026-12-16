from itertools import product

import numpy as np
import pytest

import turns
from scripts.turn_scores import components, save


def test_orthogonal_floor_and_interaction():
    sign = np.array([1, -1, 1, -1])
    turn = np.array([-1, -1, 1, 1])
    y = (1.5 + 2 * sign + 0.125 * turn + 0.5 * sign * turn)[:, None, None, None]
    for order, clock in product(turns.ORDERS, turns.SCHEDULES):
        target, v = components(y, order, clock)
        direction = order == "shown"
        winding = clock == "stagger"
        pred = (
            1.5
            + 2 * sign * direction
            + 0.125 * turn * winding
            + 0.5 * sign * turn * direction * winding
        )
        np.testing.assert_array_equal(target.ravel(), pred)
        assert v["sign"] == 4 and v["winding"] == 0.125**2 and v["interaction"] == 0.25
        assert v["floor"] == 4 * (not direction) + 0.125**2 * (not winding) + 0.25 * (
            not (direction and winding)
        )


def test_repeat_checks_every_array(tmp_path):
    p = tmp_path / "raw.npz"
    arr = dict(a=np.ones(7), b=np.zeros(3, dtype=np.float32))
    assert save(p, arr, False) == save(p, arr, True)
    with pytest.raises(FileExistsError):
        save(p, arr, False)
    with pytest.raises(ValueError):
        save(p, dict(a=arr["a"]), True)
    arr["b"][2] = 1
    with pytest.raises(AssertionError):
        save(p, arr, True)
