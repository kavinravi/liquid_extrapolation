import copy

import pytest
import torch

from exposure import H, installed
from extension.flow import STEP
from harness import TASKS, build_model
from harness.evaluation import predict
from harness.plan import load_config
from scripts.duration_embedding import compare, shift
from src.pilot import ROOT


@pytest.mark.parametrize("model", ["hybrid_feedback", "token_swiglu", "token_gru"])
def test_affine_symmetry_preserves_training_and_reproduces_hook(model):
    with installed():
        cfg = load_config(ROOT / "configs/exposure_pilot.json")
        task = TASKS["exposure_linear"]
        bank = task.batches(721, 4, 5)
        torch.manual_seed(71)
        net = build_model(task, cfg["models"][model], 8)
        saved = predict(net, task, bank, "cpu", 4)
        outputs = {}
        rows = list(compare(net, task, bank, "cpu", 4, saved, outputs))
        assert len(rows) == 32 and len(outputs) == 24
        assert max(row["half_gap"] for row in rows if row["split"] == "four") > 1e-3
        net = net.double()
        for alpha in (-1, 0, 2):
            alternate = copy.deepcopy(net)
            with torch.no_grad():
                w = alternate.embed.weight[:, -1]
                alternate.embed.bias.add_(w * ((1 - alpha) * H / STEP))
                w.mul_(alpha)
            train = bank["train"][0].double()
            torch.testing.assert_close(net(train), alternate(train), rtol=0, atol=1e-13)
            with net.embed.register_forward_pre_hook(shift(alpha)):
                for k in ("four", "order", "slow"):
                    x = bank[k][0].double()
                    torch.testing.assert_close(net(x), alternate(x), atol=1e-13, rtol=0)
