import json
from functools import cache

import pytest

import scripts.alignment_contrasts as runner
from src.pilot import ROOT


def test_families(monkeypatch):
    cfg = json.loads((ROOT / "configs/alignment.json").read_text())
    models, seeds = cfg["models"], cfg["seeds"]
    assert len(set(runner.comparisons(models))) == 259
    data = {}
    for task in cfg["tasks"]:
        for arm in models:
            for s in seeds:
                jump = 0.1 if task.endswith("reverse") else 0.2
                four = 0.01 if arm.endswith("roll") else 0.005
                data[task, arm, s] = dict(
                    jump=jump,
                    short=jump,
                    inner=0.1,
                    faster=0.2,
                    vary=0.3,
                    id=0.02,
                    four=four,
                    id_ok="True",
                    attempt="1",
                )
    data["align_linear_reverse", "event_abs_scan", seeds[0]]["attempt"] = "2"
    data["align_skew_uniform", "event_cubic_pair", seeds[0]]["id_ok"] = "False"
    data["align_abs_reverse", "token_gru", seeds[0]]["short"] = 2
    cached = cache(runner.effect)
    monkeypatch.setattr(runner, "effect", lambda v: cached(tuple(v)).copy())
    tests, pairs = runner.compute(data, models, seeds)
    assert len(tests) == 259 and len(pairs) == 4144
    assert sum(r["passes"] for r in tests if r["family"] == "order") == 175
    assert sum(r["passes"] for r in tests if r["family"] == "loss") == 23
    assert not any(r["passes"] for r in tests if r["family"] == "layer")
    assert all(r["p"] == 1 for r in tests if r["qualified"] < 16)
    assert all(
        r["p_holm"] == dict(order=180, loss=24)[r["family"]] / 32768 for r in tests if r["passes"]
    )
    data.popitem()
    with pytest.raises(ValueError):
        runner.compute(data, models, seeds)
