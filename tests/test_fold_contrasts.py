import json
from itertools import product

import pytest

from harness.plan import digest
from scripts import fold_contrasts as f, held_summary


def test_pairing_and_weight_assignment():
    seeds = list(f.BLOCKS["blend_a"])
    entries = {}
    trials = []
    for t, s, m in product(f.TASKS, seeds, f.SOURCES):
        key = f"{t}/{s}/{m}"
        entries[key] = [key, digest(key)]
        trials.append(
            ((t, m, s), dict(status="ok", attempt="1", study_id="study", trial=key))
        )
    files = {
        f"{t}/{s}/{m}": entries[f"{t}/{s}/{m if m in f.SOURCES else 'ridge_swiglu'}"][1]
        for t, s, m in product(f.TASKS, seeds, f.MODELS)
    }
    plan = dict(identity="eval", config=dict(seeds=seeds), checkpoints=files)
    receipt = dict(
        count=448,
        study="study",
        sha256=digest(entries),
        evaluation="eval",
        checked=22020096,
        maxima=dict(id=1e-6, exact=1e-7, equal=0),
    )
    f.weights(trials, plan, receipt)
    assert len(set(f.hypotheses(f.MODELS))) * len(f.TASKS) == 7936
    key = f"blend_lag/{seeds[4]}/end"
    files[key] = files[key.replace("/end", "/ridge_power")]
    with pytest.raises(ValueError, match="assignment"):
        f.weights(trials, plan, receipt)
    files[key] = files[key.replace("/end", "/ridge_swiglu")]
    receipt["maxima"]["exact"] = 0.0001
    with pytest.raises(ValueError, match="forecasts"):
        f.weights(trials, plan, receipt)


def test_checkpoint_has_no_fitting_cost(monkeypatch, tmp_path):
    s = held_summary
    row = dict(
        labels="0",
        tokens="0",
        updates="0",
        id_ok="True",
        params="10",
        attempt="1",
        status="ok",
        ms="1.7",
    )
    info = dict(planned=1, attempts=1, complete=1, replayed=1, max_abs=0)
    cfg = dict(tasks=["blend_lag"], models={"baseline": {"checkpoint": "one.pt"}})
    monkeypatch.setattr(s, "study", lambda folder: info)
    monkeypatch.setattr(s, "load_config", lambda cfg_path: cfg)
    folder = tmp_path / "stage_check"
    (folder / "report").mkdir(parents=True)
    (folder / "plan.json").write_text(json.dumps({"config": cfg}))
    (folder / "report/metrics.csv").write_text("task,model,seed,split,metric\n")
    monkeypatch.setattr(s, "OUT", tmp_path)
    monkeypatch.setattr(
        s, "rows", lambda p: [(("blend_lag", "baseline", 1), row.copy())]
    )
    key = ("blend_lag", "baseline", 1)
    assert s.read("stage_check", {})[1][key]["train_s"] == 0
    row["updates"] = "1"
    with pytest.raises(ValueError, match="Unexpected checkpoint"):
        s.read("stage_check", {})
