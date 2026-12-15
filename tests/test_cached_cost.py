import json

import pytest
import torch

from harness import TASKS, build_model
from scripts.cached_cost import response
from scripts.rollout_cost import ARMS, response as original
from src.pilot import ROOT


def test_aligned_bias_for_all_query_positions(monkeypatch):
    from torch.nn import functional as F

    attention = F.scaled_dot_product_attention

    def checked(q, k, v, *, attn_mask):
        assert attn_mask.data_ptr() % 16 == 0 and attn_mask.stride(1) % 4 == 0
        return attention(q, k, v, attn_mask=attn_mask)

    monkeypatch.setattr(F, "scaled_dot_product_attention", checked)
    x, _ = TASKS["switching"].batches(78, 4)["dt2"]
    net = build_model("switching", "gru", 16).eval()
    response(net, x[:, :7], 1)


@pytest.mark.parametrize("arm", ARMS)
def test_cached_rollout(arm):
    torch.manual_seed(11)
    cfg = json.loads((ROOT / "configs/hybrid_sweep.json").read_text())
    model = build_model("switching", cfg["models"][arm], 16).eval().double()
    x, _ = TASKS["switching"].batches(78, 4)["dt2"]
    x = x[:, :8].double()
    for n in (1, 2, 3):
        reference = original(model, x, n)
        pred = response(model, x, n)
        torch.testing.assert_close(pred, reference, atol=5e-13, rtol=0)
        changed = x.clone()
        changed[:, 1:, 0] = 91
        torch.testing.assert_close(response(model, changed, n), pred, atol=0, rtol=0)
        torch.testing.assert_close(response(model, x[:1], n), pred[:1], atol=5e-13, rtol=0)
