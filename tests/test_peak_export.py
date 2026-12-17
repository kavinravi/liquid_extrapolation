"""Independent raw trajectory and intervention checks on all terminal perturbations."""

from pathlib import Path
import json

import numpy as np
import pytest
import torch

from harness import TASKS, build_model
from latching import installed
from latching.data import TESTS, system
from scripts.peak_export import evaluate, VARIANTS
from scripts.peak_intervals import grid
from scripts.peak_reach import finite, uniform

CFG = json.loads(Path("configs/peak_pilot.json").read_text())


@pytest.mark.parametrize(
    "name", ["cell4_adaptive", "direct1_viscous", "cell8_free", "direct8_instant"]
)
@torch.inference_mode()
def test_measurements(name):
    torch.manual_seed(15)
    with installed():
        task = TASKS["peak_drag"]
        model = build_model(task, CFG["models"][name], 8).eval()
        bank = task.batches(1553, 12, 24)
    b = system(1553)[0]
    abcs = {k: grid(b, k) for k in TESTS}
    truth = {}
    for k, (x, _) in bank.items():
        if k in TESTS:
            # Recompute sensors, attention and memory independently of the shortcut.
            small = []
            for v in x.split(6):
                small.append(model(v)[:, -1, 0].numpy())
            truth[k] = np.concatenate(small)
        elif k != "train":
            truth[k] = model(x).numpy()
    panel, scores, traces, drift = evaluate(model, bank, abcs, b, truth)
    assert drift < 1e-5
    rule = name.split("_")[1]
    n = CFG["models"][name]["kwargs"]["d"]
    if rule == "adaptive":
        assert list(scores) == list(VARIANTS)
        assert len(traces) == 6 * (len(VARIANTS) - 1)
        model.last.sub.memory.rule = "frozen"
        np.testing.assert_array_equal(
            traces["frozen_id"], model(bank["id"][0].double())
        )
    else:
        assert list(scores) == [rule] and not traces
    for j, (k, g) in enumerate(abcs.items()):
        r = finite(panel[j, :, : 3 + 4 * len(g)], n, k)
        assert float(r) + 1e-12 >= scores[rule][k]
        if k == "eight":
            assert uniform(panel[j], n)["grid_robust"] >= r
