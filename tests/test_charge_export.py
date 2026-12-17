"""Check that the recovered capacitance law predicts new commands with the original head."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from capacitance import installed
from capacitance.clock import Clock
from capacitance.data import PROBES
from capacitance.models import read
from harness import TASKS, build_model
from scripts.charge_export import calibration, endpoints, with_table

CFG = json.loads(Path("configs/charge_pilot.json").read_text())
ARMS = [k for k, v in CFG["models"].items() if with_table(v)]


@pytest.mark.parametrize("name", ARMS)
@torch.no_grad()
def test_head(name):
    assert len(ARMS) == 7
    torch.manual_seed(200)
    with installed():
        t = TASKS["charge_curve"]
        model = build_model(t, CFG["models"][name], 32).eval()
        bank = t.batches(5789, 17)
        expected = {k: endpoints(model(bank[k][0]), k) for k in ("long", "pulse")}
        c, err = calibration(model, bank, expected)
        assert err == 0 and np.min(c) > 0
        p = expected["pulse"]
        for k in ("id", "history", "double", "long"):
            x = bank[k][0]
            h = read(torch.tensor(c[:, None]), x[:, PROBES:], Clock(16, "flow"))[
                :, :, 0
            ].numpy()
            pred = p[:, :1] + (p[:, 4:5] - p[:, :1]) * h
            np.testing.assert_allclose(pred, model(x)[:, PROBES:, 0], atol=5e-6)
        p[0, 0] += 0.001
        with pytest.raises(ValueError):
            calibration(model, bank, expected)
