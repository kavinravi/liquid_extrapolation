import numpy as np
import pytest

from harness import TASKS
from retrofits import installed
from scripts.hold_filters import GRIDS, calculations, ridge


@pytest.mark.parametrize("penalty", [0.001, 0.005**2])
def test_constrained_filter_coefficients(penalty):
    rng = np.random.default_rng(4132)
    table = rng.normal(size=(3, 18, 12))
    y = rng.normal(size=(3, 12))
    table[:, 3] = table[:, 4]
    n = table.shape[1]
    w = ridge(table, y, penalty, True)
    for c, z, v in zip(table, y, w, strict=True):
        lhs = np.block(
            [
                [c @ c.T + n * penalty * np.eye(n), np.ones((n, 1))],
                [np.ones((1, n)), np.zeros((1, 1))],
            ]
        )
        expected = np.linalg.solve(lhs, np.r_[c @ z, 1.0])[:-1]
        np.testing.assert_allclose(v, expected, atol=2e-11, rtol=1e-10)


def test_shared_history_and_blind_floor():
    with installed():
        bank = TASKS["blend_exchange"].batches(84168, 8)
        arr, rows = calculations("exchange", bank)
        assert len(rows) == 8
        for g in GRIDS:
            assert len({r[g + "_floor"] for r in rows}) == 1
            assert rows[0][g + "_rmse"] >= rows[0][g + "_floor"]
        np.testing.assert_allclose(
            arr["weights_id_unit_gain"].sum(1), 1, rtol=0, atol=1e-11
        )
        bank["four"][0][0, 0, 2] += 1
        with pytest.raises(ValueError, match="calibration"):
            calculations("exchange", bank)
