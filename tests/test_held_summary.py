import lzma
import shutil

import pytest

from scripts import held_summary as s


def test_held_metrics_identical_after_compression(tmp_path, monkeypatch):
    fields = {("id", "one"): "one"}
    standard = s.read("stage_check", fields)
    source = s.OUT / "stage_check"
    copy = tmp_path / source.name
    shutil.copytree(source, copy, ignore=shutil.ignore_patterns("metrics.csv"))
    raw = (source / "report/metrics.csv").read_bytes()
    (copy / "report/metrics.csv.xz").write_bytes(lzma.compress(raw))
    monkeypatch.setattr(s, "OUT", tmp_path)
    assert s.read("stage_check", fields) == standard


def test_plant_paths_checked_and_pairing(monkeypatch):
    cfg = dict(
        tasks=["plant_lag_hidden", "plant_lag_visible"], seeds=[1], models=["liquid"]
    )
    data = {
        (k, "liquid", 1): dict(
            task=k,
            seed=1,
            model="liquid",
            passed=1,
            id=0.02,
            longer=0.22,
            equal=0.03,
            uneven=0.18,
            mild=0.09,
            **{"scale_" + x: 0.5 for x in s.PLANT_GRIDS},
        )
        for k in cfg["tasks"]
    }
    monkeypatch.setattr(s, "read", lambda *a: (cfg, data))
    monkeypatch.setattr(s, "write_csv", lambda *a: None)
    _, out = s.plant("test")
    r = out["plant_lag_visible", "liquid", 1]
    assert (r["margin"], r["grid"], r["ratio"]) == pytest.approx((0.20, 0.15, 0.44))
    r["scale_equal"] = 0.499
    with pytest.raises(ValueError):
        s.plant("test")


def test_calibration_only_uses_validation_rmse(monkeypatch):
    captured = {}

    def read(name, fields):
        assert all(k[0] == "id" for k in fields)
        high = name.endswith("high")
        cfg = dict(
            tasks=["a"],
            models=["m"],
            seeds=list(range(160)),
            training=dict(learning_rate=0.003 if high else 0.001),
        )
        data = {
            ("a", "m", j): dict(
                passed=1, id=4 if high else 1 if j % 2 else 9, rollout=1 if high else 4
            )
            for j in range(160)
        }
        return cfg, data

    monkeypatch.setattr(s, "read", read)
    monkeypatch.setattr(s, "write_csv", lambda p, rows: captured.update({p.name: rows}))
    assert s.calibrate() == 0.001
    r = captured["array_calibration.csv"]
    assert [x["pooled"] for x in r] == pytest.approx([3, 4])
    assert [x["selected"] for x in r] == [1, 0]


@pytest.mark.parametrize(
    "name",
    [
        "schedule_valve_visible",
        "plant_lag_hidden",
        "array_co_cal",
        "array_methane",
        "response_co_cal",
        "response_methane",
    ],
)
def test_task_can_fit_export_and_replay(name, tmp_path, monkeypatch):
    import csv
    import json
    import numpy as np
    import transients
    from harness.plan import load_config
    from harness.runner import run
    from harness.report import report
    from harness.replay import replay_all
    from scripts.sweep_audit import tasks

    rng = np.random.default_rng(9)
    bank = (
        rng.random((16, 97, 16)).astype("f"),
        rng.random((16, 2, 2)),
        np.broadcast_to(np.arange(97) * 0.5, (16, 97)),
    )
    monkeypatch.setattr(transients, "records", lambda mix: ((8, 4, 4), bank))
    spec = "liquid"
    if name.startswith("response"):
        spec = dict(
            factory="responses:Direct", kwargs=dict(spec=spec, features="known")
        )
    cfg = tmp_path / "model.json"
    cfg.write_text(
        json.dumps(
            dict(
                tasks=[name],
                models={"control": spec},
                seeds=[145],
                training=dict(width=8, batch_size=4, steps=2, warmup=1),
                eval_size=4,
            )
        )
    )
    root = tmp_path / "study"
    with tasks(name):
        assert run(load_config(cfg), root) == 0
        assert report(root)
        assert replay_all([root], tmp_path / "replay.json", "cpu", config=cfg) == 0
        with (root / "report/metrics.csv").open() as f:
            seen = {(r["split"], r["metric"]) for r in csv.DictReader(f)}
        if name.startswith(("array", "response")):
            assert ("id", "event") in seen and (("longer", "event") in seen) == (
                not name.endswith("_cal")
            )
        else:
            assert ("uneven", "signal") in seen
            assert (("choose_longer", "regret") in seen) == name.startswith("schedule")
