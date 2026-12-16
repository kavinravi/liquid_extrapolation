import random
import json

import pytest
import torch

from harness import build_model
from scripts import graft_cost as g
from src.pilot import ROOT


@pytest.mark.parametrize("model", g.ARMS)
def test_cost_replay_and_incremental(model):
    cfg = json.loads((ROOT / "configs/graft_rep_high.json").read_text())
    torch.manual_seed(18)
    net = build_model("switching", cfg["models"][model], 16).eval()
    x = torch.randn(4, 4, 4)
    x[..., 3].uniform_(0.55, 0.65)
    y = torch.randn(4, 4, 1)
    ref = {
        k: g.rollout_cost.response(net, x, n).numpy()
        for n, k in [(1, "dt2_path"), (3, "dt2_fine")]
    }
    rows, data = g.check(net, x, y, 4, ref, "cpu", random.Random(124))
    assert len(data) == 7
    assert {(r["batch"], r["folds"]) for r in rows} == {
        (i, j) for i in (1, 4) for j in (1, 2, 3)
    }
    assert max(r["cache_error"] for r in rows) < 1e-5


def test_summary_uses_actual_trials_and_all_rounds(tmp_path, monkeypatch):
    from scripts import graft_cost_report as c

    trials = []
    rows = []
    for m in c.ARMS:
        for s in range(24):
            trials.append(dict(seed=s, model=m, status="ok", trial=m + str(s)))
            rows.extend(
                dict(
                    seed=s,
                    model=m,
                    worker=c.assignment("switching", s, 4),
                    trial=m + str(s),
                    folds=i,
                    batch=b,
                    rmse=0.02,
                    ms=6,
                    peak_bytes=400,
                    batch_error=0,
                    cache_error=0,
                    **{f"ms_{j}": j + 1 for j in range(9)},
                )
                for i in (1, 2, 3)
                for b in (1, 128)
            )
    (tmp_path / "report").mkdir()
    c.write_csv(tmp_path / "report/trials.csv", trials)
    c.validate(rows, tmp_path)
    for w in range(4):
        folder = tmp_path / f"worker-{w}"
        folder.mkdir()
        selected = [r for r in rows if r["worker"] == w]
        c.write_csv(folder / "timing.csv", selected)
        for start in range(0, len(selected), 6):
            first = selected[start]
            f = folder / f"{first['seed']}-{first['model']}.npz"
            f.write_bytes(b"placeholder")
            samples = [
                {
                    k: v
                    for k, v in r.items()
                    if k not in ("seed", "model", "worker", "trial")
                }
                for r in selected[start : start + 6]
            ]
            c.write_json(
                f.with_suffix(".json"),
                dict(trial=first["trial"], rows=samples, sha256=c.file_hash(f)),
            )
    monkeypatch.setattr(c, "read_manifest", lambda source: {"identity": "test"})
    c.merge(tmp_path, tmp_path)
    c.validate(c.read(tmp_path / "scores.csv"), tmp_path)
    with pytest.raises(ValueError, match="overwrite"):
        c.merge(tmp_path, tmp_path)
    f.write_bytes(b"altered")
    with pytest.raises(ValueError, match="hash"):
        c.merge(tmp_path, tmp_path)
    with pytest.raises(ValueError):
        c.validate(rows[:-1], tmp_path)
    rows[0]["ms"] = 5
    with pytest.raises(ValueError):
        c.validate(rows, tmp_path)
