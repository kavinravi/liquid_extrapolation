import json

import pytest
import torch

from basisfit import Basis
from harness import TASKS, runner
from harness.plan import digest, load_config, manifest
from harness.replay import replay
from harness.storage import snapshot
from retrofits import installed
from scripts.hold_verify import verify
from src.pilot import ROOT
from study.run import file_hash


def test_hold_cpu_end_to_end(tmp_path, monkeypatch):
    t = "blend_lag"
    s = 84168
    work = tmp_path / "package"
    work.mkdir()
    monkeypatch.chdir(work)
    src = tmp_path / "sweeps/blend_a"
    with installed():
        old = manifest(load_config(ROOT / "configs/blend_a.json"))
        src.mkdir(parents=True)
        snapshot(src, old)
        (src / "manifest.json").write_text(json.dumps(old))
        cfg = load_config(ROOT / "configs/hold_pilot.json")
        cfg.update(tasks=[t], seeds=[s], eval_size=4, eval_batch=4)
        models = [
            "ridge_swiglu",
            "ridge_two_stage_both",
            "end",
            "two_stage_both_decay",
            "two_stage_both_local",
        ]
        cfg["models"] = {m: cfg["models"][m] for m in models}
        for m in models[:2]:
            net = Basis(TASKS[t], 48, **cfg["models"][m]["kwargs"])
            key = f"{t}/{s}/{m}"
            d = src / "trials" / key / "attempt-001"
            d.mkdir(parents=True)
            torch.save(net.state_dict(), d / "weights.pt")
            rec = dict(
                study=old["identity"],
                key=key,
                status="ok",
                attempt=1,
                updates=2048,
                trial=digest([old["identity"], key, {}]),
                data={},
                files={"weights.pt": file_hash(d / "weights.pt")},
            )
            (d / "record.json").write_text(json.dumps(rec | dict(sha256=digest(rec))))
        pre = verify(cfg, None)
        assert pre["originals"] == 2
        out = tmp_path / "hold"
        assert runner.run(cfg, out) == 0
        result = verify(cfg, out)
        assert result["checked"] == 3 * 4 * (12 + 24 + 48 + 96)
        assert all(result[k] == v for k, v in pre.items())
        for m in models:
            case = out / "trials" / t / str(s) / m / "attempt-001"
            assert replay(case, "cpu", cfg)["max_abs"] == 0
        cfg["models"][models[-1]]["checkpoint"] = cfg["models"]["ridge_swiglu"][
            "checkpoint"
        ]
        with pytest.raises(ValueError, match="assignment"):
            verify(cfg, None)
