"""Exercise one tiny CPU training and replay through the real plug-in interface."""

import json

import torch

from basisfit import Basis
from harness import TASKS, runner
from harness.plan import digest, load_config, manifest
from harness.replay import replay
from harness.storage import snapshot
from retrofits import installed
from scripts import retro_summary
from scripts.retro_verify import verify
from src.pilot import ROOT
from study.run import file_hash


def test_restore_and_replay(tmp_path, monkeypatch):
    seed = 84168
    t = "blend_exchange"
    src = tmp_path / "sweeps/blend_a"
    location = tmp_path / "package"
    location.mkdir()
    monkeypatch.chdir(location)
    with installed():
        teacher = Basis(TASKS[t], 48, spec="swiglu")
        cfg = load_config(ROOT / "configs/retro_pilot.json")
        key = f"{t}/{seed}/ridge_swiglu"
        folder = src / "trials" / key / "attempt-001"
        folder.mkdir(parents=True)
        meta = manifest(load_config(ROOT / "configs/blend_a.json"))
        snapshot(src, meta)
        (src / "manifest.json").write_text(json.dumps(meta))
        torch.save(teacher.state_dict(), folder / "weights.pt")
        # Unit-test fixture. Only the new branch is actually fitted in this test.
        trial = dict(
            status="ok",
            study=meta["identity"],
            attempt=1,
            updates=2048,
            key=key,
            trial=digest([meta["identity"], key, {}]),
            data={},
            files={"weights.pt": file_hash(folder / "weights.pt")},
        )
        (folder / "record.json").write_text(
            json.dumps(trial | dict(sha256=digest(trial)))
        )
        cfg.update(
            tasks=[t],
            seeds=[seed],
            eval_size=6,
            eval_batch=6,
            models={
                m: cfg["models"][m]
                for m in ("ridge_swiglu", "end", "raw_liquid", "end_stages")
            },
        )
        cfg["training"].update(batch_size=4, steps=3, warmup=1)
        out = tmp_path / "run"
        assert runner.run(cfg, out) == 0
        proof = verify(cfg, out)
        assert proof["adapted"] == proof["loaded"] == 2
        assert proof["checked"] == 3 * 6 * (12 + 24 + 48 + 96)
        for m in cfg["models"]:
            row = replay(out / "trials" / t / str(seed) / m / "attempt-001", "cpu", cfg)
            assert row["max_abs"] == 0 and "checks" in row


def test_checked_pilot_summary(monkeypatch, capsys):
    saved = {}
    monkeypatch.setattr(
        retro_summary, "save", lambda name, cfg, rows: saved.update(rows)
    )
    retro_summary.process("retro_pilot")
    assert len(saved) == 864
    assert sum(v["adapted"] for v in saved.values()) == 576
    assert capsys.readouterr().out.strip() == "retro_pilot 864 864"
