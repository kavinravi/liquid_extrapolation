import json

import pytest
import torch

from basisfit import Basis
from harness import TASKS, runner
from harness.plan import digest, load_config, manifest
from harness.replay import replay
from harness.storage import snapshot
from spans import Span, count, installed, treatments
from contexts import META
from harness.evaluation import check_model
from harness import report
from scripts.span_verify import verify
from src.pilot import ROOT
from study.run import file_hash


def test_span_cpu_end_to_end(tmp_path, monkeypatch):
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
        cfg = load_config(ROOT / "configs/span_pilot.json")
        cfg.update(tasks=[t], seeds=[s], eval_size=4, eval_batch=4)
        models = [
            "ridge_swiglu",
            "ridge_two_stage_both",
            "swiglu_binary_end",
            "two_stage_both_slow_decay",
            "two_stage_both_binary_repeat",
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
        out = tmp_path / "span"
        assert runner.run(cfg, out) == 0
        result = verify(cfg, out)
        assert result["checked"] == 3 * 4 * 12
        assert result["samples"] == 7 * 25
        assert all(result[k] == v for k, v in pre.items())
        for m in models:
            case = out / "trials" / t / str(s) / m / "attempt-001"
            costs = report.attempt_row(json.loads((case / "record.json").read_text()))
            assert costs["long_ms"] > 0
            assert bool(costs["fine_ms"]) == m.startswith("ridge_")
            assert replay(case, "cpu", cfg)["max_abs"] == 0
        cfg["models"][models[-1]]["checkpoint"] = cfg["models"]["ridge_swiglu"][
            "checkpoint"
        ]
        with pytest.raises(ValueError, match="assignment"):
            verify(cfg, None)


@pytest.mark.parametrize("src,clock,method", list(treatments()))
def test_ordinary_and_repetition(src, clock, method):
    torch.manual_seed(11119)
    cfg = json.loads((ROOT / "configs/span_pilot.json").read_text())
    with installed():
        task = TASKS["blend_lag"]
        bank = task.batches(84168, 4)
        spec = cfg["models"]["ridge_" + src]["kwargs"]["spec"]
        ref = Basis(task, 16, spec=spec).double().eval()
        edit = Span(task, 16, spec=spec, source=src, clock=clock, method=method)
        edit.double().eval().load_state_dict(ref.state_dict())
        x = bank["id"][0].double()
        torch.testing.assert_close(ref(x), edit(x), atol=1e-11, rtol=1e-11)
        x = bank["spread"][0].double()
        if method == "repeat":
            pred = edit(x)
            for i, path in enumerate(x):
                n = count(path[:, -1], clock).long()
                tokens = path.repeat_interleave(n, dim=0)
                tokens[1:, :META] = 0
                tokens[:, -1] = (path[:, -1] / n).repeat_interleave(n)
                expected = ref(tokens[None])[0, n.cumsum(0) - 1]
                torch.testing.assert_close(pred[i], expected, atol=1e-11, rtol=1e-11)
        if clock in ("mean", "clip", "slow"):
            for k in (1, 2, 4):
                x[..., -1] = k * 0.325 - 1e-9
                left = edit(x)
                x[..., -1] += 2e-9
                torch.testing.assert_close(left, edit(x), atol=1e-7, rtol=1e-7)
        check_model(edit.float(), task, bank["alternate"][0])
