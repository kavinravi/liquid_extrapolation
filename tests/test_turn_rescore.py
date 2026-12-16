from copy import deepcopy

import pytest

from scripts.turn_replay import recognized
from scripts.turn_rescore import diagnostic
from study.run import file_hash


def test_failure_is_never_qualified(tmp_path):
    error = "ValueError: Model failed row_order probe, max error 1.729e-06"
    assert recognized("axis", error)
    assert recognized("cfc", error)
    assert not recognized("axis", error.replace("row_order", "future"))
    assert not recognized("linear", error)
    (tmp_path / "predictions.npz").write_bytes(b"unchanged bytes")
    r = dict(
        key="motion/47013/axis",
        error="traceback\n" + error + "\n",
        status="failed",
        files={"weights.pt": "original"},
    )
    original = deepcopy(r)
    c = dict(
        key=r["key"],
        error=error,
        diagnostic_id=True,
        weights="original",
        metrics={},
        predictions=file_hash(tmp_path / "predictions.npz"),
    )
    row, folder = diagnostic(r, c, tmp_path)
    assert folder == tmp_path and row["diagnostic_id"] and not row["id_ok"]
    assert r == original and row["status"] == "failed"
    (tmp_path / "predictions.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Diagnostic mismatch"):
        diagnostic(r, c, tmp_path)
