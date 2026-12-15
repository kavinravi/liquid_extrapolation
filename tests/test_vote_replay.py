from unittest.mock import patch

import numpy as np
import pytest
import torch

from scripts import vote_replay as replay
from study.run import file_hash

ERROR = "Model failed batch_shape_fp64 probe, max error 2.429e-09"


def test_failed_control_only(tmp_path):
    with patch.dict(replay.TASKS):
        replay.install()
        cfg = replay.load_config(replay.CONFIG)
        task = replay.TASKS[cfg["tasks"][0]]
        seed = cfg["seeds"][0]
        tag = task.name + "/" + str(seed) + "/"
        ok = dict(status="ok", key=tag + "linear", updates=768, attempt=1)
        failed = ok | dict(
            status="failed",
            key=tag + "point_gru",
            error=f"ValueError: {ERROR}",
            files={"weights.pt": "dummy"},
            data={},
        )
        assert replay.partition([ok, failed], 768) == ([ok], [failed])
        for change in (
            {"attempt": 2},
            {"updates": 767},
            {"key": tag + "vote1"},
            {"error": "ValueError: bad"},
        ):
            with pytest.raises(ValueError):
                replay.partition([ok, failed | change], 768)
        folder = tmp_path / "trials" / failed["key"] / "attempt-001"
        folder.mkdir(parents=True)
        net = replay.initialize(
            task, cfg["models"]["point_gru"], cfg["training"]["width"], seed, "cpu"
        )
        torch.save(net.state_dict(), folder / "weights.pt")
        (folder / "record.json").write_text("{}")
        bank = task.batches(seed, 4)
        with patch.object(replay, "open_bank", return_value=bank):
            with pytest.raises(ValueError, match="did not reproduce"):
                replay.probe(tmp_path, failed, cfg, "cpu")
            with patch.object(replay, "probe_bank", side_effect=ValueError(ERROR)):
                data = replay.probe(tmp_path, failed, cfg, "cpu")
        assert len(data["checks"]) == 8 * len(bank)
        path = tmp_path / data["saved"]
        assert data["sha256"] == file_hash(path)
        with np.load(path) as f:
            for row in data["checks"]:
                name = row["split"] + "_" + str(row["bits"])
                y = f[name + "_" + row["check"]]
                x = f[name][: len(y), : y.shape[1]]
                assert (x.argmax(-1) != y.argmax(-1)).sum() == row["flips"]
                assert abs(y - x).max() == row["maximum"]
