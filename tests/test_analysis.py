import numpy as np
import pytest

from scripts.compare import crossfit, effect, holm
from scripts.study_audit import verify_predictions


def test_exact_sign_and_holm_adjustment():
    rows = [
        effect(np.ones(8)),
        effect(np.zeros(8)),
        effect([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    ]
    holm(rows)
    assert rows[0]["low"] == rows[0]["high"] == 1
    assert [r["p"] for r in rows] == [2 / 256, 1.0, 4 / 256]
    assert [r["p_holm"] for r in rows] == [6 / 256, 1.0, 8 / 256]
    assert effect([1.0, -1.0, 2.0, -2.0])["p"] == 1
    with pytest.raises(ValueError):
        effect([0.5])


def test_crossfit_oof_isolation():
    rows = [
        dict(task="switching", arm="cfc", seed=i, variant=v, id=err, lr=lr, id_ce=None, d2=-err)
        for i in range(4)
        for v, lr, err in [("base", 0.003, 0.2), ("lr1", 0.001, 0.3), ("lr6", 0.006, 0.4)]
    ]
    rows[0]["id"] = 3.0
    result = crossfit(rows)
    assert [r["chosen"] for r in result] == ["base", "lr1", "lr1", "lr1"]
    assert result[0]["id"] == 3.0


def test_prediction_audit_and_corruption(tmp_path):
    y = np.zeros((3, 4), dtype=np.int64)
    np.savez(tmp_path / "predictions.npz", id=np.zeros((*y.shape, 2)))
    scores, loss = verify_predictions(tmp_path, {"id": y})
    assert scores["id"]["final"] == 1 and loss == pytest.approx(np.log(2))
    np.savez(tmp_path / "predictions.npz", id=np.full((*y.shape, 2), np.nan))
    with pytest.raises(AssertionError):
        verify_predictions(tmp_path, {"id": y})


def test_paired_hold_and_subdivision():
    from scripts.structured_results import paired

    a = dict(fit=True, qualified=True, x8_rmse=0.12, x3_rmse=0.14)
    b = dict(
        fit=True, qualified=True, x8_rmse=0.4, x3_rmse=0.3, x8_fine_rmse=0.1, x3_fine_rmse=0.11
    )
    x = {i: a for i in range(8)}
    y = {i: b for i in range(8)}
    assert paired(x, y)["lead"]
    assert paired(x, y, True)["benefit"] == pytest.approx(-0.02)
    x[3] = dict(fit=False)
    out = paired(x, y)
    assert out["n"] == 7 and not out["lead"] and not out["all_fits"]
