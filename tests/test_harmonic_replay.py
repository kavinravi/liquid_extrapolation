from unittest.mock import patch

import numpy as np
import pytest
import torch

import curved
from scripts import harmonic_replay as replay


@pytest.mark.parametrize("evaluation", [False, True])
def test_reproduce_and_reject(tmp_path, evaluation):
    with curved.installed():
        cfg = replay.load_config(replay.CONFIG)
        task = replay.TASKS["feature_local"]
        arm = "raw_table_feedback"
        fit = cfg["training"]
        fit.update(batch_size=4, steps=3, warmup=1)
        bank = task.batches(108, 4, 12)
        net = replay.initialize(task, cfg["models"][arm], fit["width"], 108, "cpu")
        with torch.no_grad():
            net.base.table.fill_(float("nan"))
        ok = dict(status="ok", attempt=1, previous=[])
        r = ok | dict(status="failed", key=f"feature_local/108/{arm}", data={}, files={})
        folder = tmp_path / "trials" / r["key"] / "attempt-001"
        folder.mkdir(parents=True)
        (folder / "record.json").write_text("{}")
        if evaluation:
            torch.save(net.state_dict(), folder / "weights.pt")
            r.update(updates=3, attempted=3, error=replay.PRED + "id", files={"weights.pt": "w"})
        else:
            with pytest.raises(FloatingPointError):
                replay.train(net, task, bank["train"], fit, folder, "cpu", r)
            r.update(error=replay.LOSS + "1", files={"training.npy": "t"})
        assert replay.partition([ok, r], 3) == ([ok], [r])
        for change in (
            dict(attempt=2),
            dict(status="running"),
            dict(updates=2),
            dict(error="disk full"),
        ):
            with pytest.raises(ValueError):
                replay.partition([ok, r | change], 3)
        with (
            patch.object(replay, "open_bank", return_value=bank),
            patch.object(replay, "initialize", return_value=net),
        ):
            result = replay.reproduce(tmp_path, r, cfg, "cpu")
        path = tmp_path / result["saved"]
        assert result["sha256"] == replay.file_hash(path)
        with np.load(path, allow_pickle=False) as raw:
            if evaluation:
                assert result["bad"]["id"] == np.isnan(raw["id"]).sum() > 0
            else:
                assert result["attempted"] == 1
                assert np.isnan(raw["trace"]["token_loss"][0]).all()
