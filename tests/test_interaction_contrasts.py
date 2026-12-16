import json
from statistics import fmean

import pytest

from scripts import conditional_contrasts, interaction_contrasts as analysis
from src.pilot import ROOT


def test_comparisons(monkeypatch):
    cfg = json.loads((ROOT / "configs/interaction_replication.json").read_text())
    for task in cfg["tasks"]:
        pairs = list(analysis.inventory(task, cfg["models"]))
        assert len({frozenset(k) for k in pairs}) == len(pairs) == 19
        assert (("full8", "series8") in pairs) == (task == "feature_single")

    def effect(x):
        v = fmean(x)
        return dict(benefit=v, low=v, high=v, p=0.0001 if v else 1)

    for module in (analysis, conditional_contrasts):
        monkeypatch.setattr(module, "effect", effect)
    row = dict(id_ok="True", attempt="1", long=0.2, coarse=0.2, uneven=0.2, weak_sign_mse=0.2)
    for k in ("id", "mild", "weak"):
        row.update({k: 0.4, k + "_zero": 0.6, k + "_bayes_mse": 0.7})
    for name in ("rank4", "pooled", "arrival", "raw4"):
        row.update(
            {
                "mild_" + name: 0.2,
                "weak_" + name: 0.1 if name == "rank4" else 0.3,
                "weak_" + name + "_sign_mse": 0.8,
            }
        )
    data = {
        (t, m, s): row | (dict(weak=0.2) if m == "series8" else {})
        for t in cfg["tasks"]
        for m in cfg["models"]
        for s in cfg["seeds"]
    }
    data["feature_poly", "series8", cfg["seeds"][0]]["id_ok"] = "False"
    tests, rows = analysis.compute(data, cfg)
    assert len(tests) == 296 and len(rows) == 4736
    assert all(r["p_holm"] == 1 for r in tests if r["qualified"] != 16)
    for r in tests:
        if r["category"] == "within" and r["qualified"] == 16:
            assert r["passes"] and r["benefit"] == pytest.approx(0.2)
            assert r["p_holm"] == pytest.approx(0.0372)
        if r["category"] == "recalibrated":
            assert not r["passes"]
