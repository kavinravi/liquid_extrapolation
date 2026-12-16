import numpy as np
import pytest

from scripts.gap_contrasts import N, METRICS, contrast, decide, robust, vector
from scripts.compare import holm


def test_removing_device_removes_both_incident_edges():
    gain = np.full(N, -1.0)
    gain[[5, 7]] = 30
    assert robust(gain, False)["min_omit"] == -1
    assert robust(gain, True)["min_omit"] > 0
    assert robust(gain, True)["min_type"] == -1


def test_order_threshold_and_no_fake_repeated_devices():
    methods = {"neural": 0.25, "invalid": 0.1, "linear": 0.5, "persist": 0.5}
    passed = {k: np.ones(N, bool) for k in methods}
    passed["invalid"][9] = False
    v = {
        (k, m): np.full((24, 24), p * (1 if "order" in m else 100))
        for k, p in methods.items()
        for m in METRICS
    }
    table = contrast("rapid", v, passed)
    assert len(table) == 38
    holm(table)
    assert sum(decide(r) == 1 for r in table) == 10
    for r in table:
        if r["model"] == "neural" and r["control"] == "linear":
            assert decide(r) == 1 and r["qualified"] == N
            if r["metric"] == "order":
                assert decide(r | dict(benefit=0.029)) == 0
            assert decide(r | dict(min_omit=-1.0)) == 0
        if r["model"] == "invalid" or r["control"] == "invalid":
            assert decide(r) == 0
        if r["model"] in ("linear", "persist"):
            assert r["n"] == 0 and r["p"] == 1 and r["raw_p"] == ""


def test_weighting_reconstructed():
    row = {f"gap_novel_order{i:02d}": i / 24 for i in range(24)}
    row["gap_novel_order"] = 11.5 / 24
    assert vector(row, "novel", "order").shape == (N,)
    with pytest.raises(ValueError):
        vector(row | dict(gap_novel_order=0.5), "novel", "order")
