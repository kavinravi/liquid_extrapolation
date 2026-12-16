import json
from pathlib import Path

import numpy as np
import pytest
import torch

import blends
from harness import TASKS, build_model
from scripts.four_extract import PROGRAM, experiment, methods
from scripts.transient_bound import COMMANDS
import settling
from src.pilot import ROOT


@pytest.mark.parametrize(
    "name,count", [("blend_a", 10), ("blend_b", 10), ("settle_pilot", 43)]
)
def test_all_selected_encoders(name, count):
    assert np.array_equal(np.asarray(PROGRAM) * 1000, COMMANDS)
    cfg = json.loads(Path(ROOT, f"configs/{name}.json").read_text())
    active = settling if name == "settle_pilot" else blends
    torch.manual_seed(153412)
    with active.installed():
        models = methods(cfg)
        assert len(models) == count
        for m in models:
            spec = cfg["models"][m]
            net = build_model(TASKS[cfg["tasks"][0]], spec, 16)
            raw = experiment(net)
            assert (
                np.array_equal(raw["control"][..., 0], raw["control"][..., 1])
                or np.max(np.abs(np.diff(raw["control"], axis=-1))) < 1e-9
            )
            for g in ("one", "eight"):
                assert raw[g].shape == (2, 7) and np.isfinite(raw[g]).all()
                if not spec["kwargs"].get("unit", False):
                    assert np.array_equal(raw[g][:, 0], np.zeros(2))
