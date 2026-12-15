import numpy as np
import pytest

from scripts.drive_forecast import outputs
from scripts.drive_scores import contrasts, scores, targets


def test_drive_phases_and_measurement_order():
    q = np.arange(400.0, 500.0)
    indicators = np.tile(q, (5, 1))
    values = targets(indicators)
    np.testing.assert_array_equal(values["coarse"][0], np.arange(405, 500, 5))
    np.testing.assert_array_equal(values["interior"][0].ravel(), q[q % 5 != 0])
    np.testing.assert_array_equal(values["earlier"] + 1, values["interior"])
    with pytest.raises(ValueError):
        targets(indicators[:, :97])
    held = np.tile(350 + np.arange(30)[None, :, None] * 5 + np.arange(-1, 4) * 5, (5, 1, 1))
    data = outputs(held, True)
    rows = list(scores({}, data, values))
    assert len(rows) == 147
    for r in rows:
        if r["group"] == "uniform":
            assert r["n"] == (38 if r["shift"] == "coarse" else 160)
        if r["rule"] not in ("left", "right"):
            assert r["rmse"] == pytest.approx(1 if r["shift"] == "earlier" else 0, abs=1e-10)


def test_drive_contrasts_sensitivity_and_id():
    seeds = range(12)
    data = [
        dict(model=m, seed=s, group=g, shift=h, rule=r, rmse=v, qualified="True")
        for m in ("gru_odd", "liquid_odd", "point_gru", "point_liquid")
        for s in seeds
        for g, h in [("uniform", "interior"), ("uniform", "earlier"), ("binary", "interior")]
        for r, v in [
            ("signed_linear", 2.0),
            ("measured_linear", 3.0),
            ("signed_quadratic", 1.0),
            ("signed_centered", 2.0),
            ("measured_quadratic", 3.0),
        ]
    ]
    tests, pairs = contrasts(data, seeds)
    assert len(pairs) == 192 and sum(t["passes"] for t in tests) == 16
    data[0]["qualified"] = "False"
    assert sum(r["passes"] for r in contrasts(data, seeds)[0]) == 14
    data[0]["qualified"] = "True"
    data[7]["rmse"] = 50.0
    assert sum(r["passes"] for r in contrasts(data, seeds)[0]) == 13
    assert any(r["p"] == 1 for r in contrasts(data[1:], seeds)[0])
