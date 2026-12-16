import pytest
from scripts.flux_tables import decisions, METRICS


def test_material_decisions_require_all_companions():
    rows = [
        dict(model="a", control="b", band="dense", metric=k, direction=1)
        for k in METRICS
    ]

    def check():
        (r,) = decisions(rows)
        return r["trajectory"], r["return"], r["direction"]

    assert check() == (1, 1, 1)
    for row in rows:
        if row["metric"] in (
            "separate_rmse",
            "balanced",
            "loop_terminal",
            "separate_terminal",
        ):
            row["direction"] = -1
    assert check() == (0, -1, 0)
    with pytest.raises(ValueError):
        list(decisions(rows[:-1]))
    with pytest.raises(ValueError):
        list(decisions(rows + rows))
