import pytest
from scripts.ring_summary import check


def test_weighted_errors_and_gate():
    row = {"id_rmse": 5, "id_work": 0.3, "id_dense": 0.2, "passed": 1, "id_floor": 6}
    items = [dict(rmse=7, work=0.4, dense=0.1), dict(rmse=1, work=0.1, dense=0.3)]
    check(row, items, "id")
    assert row["id_cross"] == 1
    row["passed"] = 0
    check(row, items, "id")
    assert row["id_cross"] == 0
    with pytest.raises(ValueError, match="weighted"):
        check(row | dict(id_dense=0.4), items, "id")
    with pytest.raises(ValueError, match="field"):
        check(row | dict(id_rmse=4), items, "id")
