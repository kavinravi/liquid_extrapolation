import json
from collections import Counter

import pytest

from scripts.evidence_contrasts import comparisons, learned, pair, placement
from src.pilot import ROOT


def test_comparison_inventory():
    groups = list(comparisons())
    cfg = json.loads((ROOT / "configs/evidence_replication.json").read_text())
    assert Counter(g for g, _, _ in groups) == dict(
        direct=14, structure=3, controller=3, update=9, scale=4
    )
    assert len({(a, b) for _, a, b in groups}) == 33
    assert set(cfg["models"]) == {name for _, a, b in groups for name in (a, b)}


def test_placement_inventory():
    groups = list(placement())
    cfg = json.loads((ROOT / "configs/innovation_replication.json").read_text())
    assert Counter(g for g, _, _ in groups) == dict(
        placement=10, late=12, structure=1, geometry=8, early=9, power=6
    )
    assert len({(a, b) for _, a, b in groups}) == len(groups) == 46
    assert set(cfg["models"]) == {name for _, a, b in groups for name in (a, b)}


def test_feature_inventory():
    cfg = json.loads((ROOT / "configs/feature_replication.json").read_text())
    groups = list(learned(cfg["models"]))
    assert Counter(g for g, _, _ in groups) == dict(
        stein=19, early=5, table=3, rotation=3, linear=2, raw=2, disk=1, liquid=1
    )
    assert len({frozenset((a, b)) for _, a, b in groups}) == len(groups) == 36
    assert set(cfg["models"]) == {name for _, a, b in groups for name in (a, b)}


def test_larger_gain_requires_extra_improvement(monkeypatch):
    from statistics import fmean

    from scripts import conditional_contrasts as controls
    from scripts import evidence_contrasts as analysis

    cfg = json.loads((ROOT / "configs/innovation_replication.json").read_text())

    def constant_effect(x):
        mean = fmean(x)
        return dict(benefit=mean, low=mean, high=mean, p=1e-4 if mean else 1.0)

    monkeypatch.setattr(analysis, "effect", constant_effect)
    monkeypatch.setattr(controls, "effect", constant_effect)
    r = dict(attempt="1", id_ok="True", long=0, coarse=0, uneven=0, weak_sign_mse=1)
    for k in ("weak", "mild", "id"):
        r.update({k: 0.4, k + "_zero": 0.6, k + "_bayes_mse": 0.8})
    data = {
        (t, m, s): r
        | (dict(weak=0.2, id=0.2 if t == cfg["tasks"][0] else 0.39) if m == "late_feedback" else {})
        for t in cfg["tasks"]
        for m in cfg["models"]
        for s in cfg["seeds"]
    }
    data[cfg["tasks"][2], "late_feedback", cfg["seeds"][0]]["id_ok"] = "False"
    tests, pairs = analysis.compute(data, cfg, analysis.LATE)
    assert len(pairs) == 2944
    rows = [v for v in tests if v["model"] == "late_feedback" and v["control"] == "feedback"]
    assert [v["passes"] for v in rows] == [True, True, False, True]
    assert [v["larger"] for v in rows] == [False, True, False, True]
    assert rows[1]["gain_p_holm"] == pytest.approx(368e-4)
    assert rows[2]["p_holm"] == rows[2]["gain_p_holm"] == 1


def test_paired_cost():
    row = {
        "attempt": "1",
        "id_ok": "True",
        "long": 0.19,
        "coarse": 0.2,
        "uneven": 0.11,
        "weak_sign_mse": 1.1,
    }
    for name in ("id", "weak", "mild"):
        row.update({name: ".1", name + "_zero": ".3", name + "_bayes_mse": ".77"})
    other = row | dict(weak=".4", mild=".11", id=".05", weak_sign_mse=0.9)
    p = pair(row, other)
    assert p["first"] and p["control_id"]
    assert p["benefit"] == pytest.approx(0.3) and p["id"] < 0 and p["weak_sign_mse"] < 0
    with pytest.raises(ValueError):
        pair(row, other | dict(mild_bayes_mse="2"))
