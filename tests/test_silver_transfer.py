import numpy as np
import pytest
import torch

from harness import build_model
from harness.plan import load_config
from scripts.silver_transfer import (
    DROP,
    GRID,
    OFFICIAL,
    WARM,
    blocks,
    predict,
    scores,
    stitch,
    token_forward,
)
from silverbox.evaluate import TASK, TRAIN, installed


@pytest.mark.parametrize("n", [51, 82, 83, 8192, 21688, 40475])
@pytest.mark.parametrize("length", GRID)
def test_coverage(n, length):
    x = torch.arange(n).double().view(-1, 1)
    b = blocks(x, length)
    result = stitch(b[..., 0].numpy(), n, length)
    np.testing.assert_array_equal(result, np.arange(DROP, n))
    assert b[0, 0, 0] == (DROP - WARM if length else 0)
    if length:
        assert (b[:-1, -WARM:] == b[1:, :WARM]).all()


def test_slices():
    assert OFFICIAL["multisine"].start == TRAIN.stop
    assert OFFICIAL["arrow"].stop <= TRAIN.start
    target = np.zeros(40475 - DROP)
    pred = target.copy()
    pred[-8475:] = 1
    a, b, c = scores(pred, target, "arrow")
    assert (a["n"], b["n"], c["n"]) == (40425, 31950, 8475)
    assert b["volts"] == 0 and c["volts"] == 1
    pred[-1] = np.inf
    assert [r["finite"] for r in scores(pred, target, "arrow")] == [False, True, False]


@torch.inference_mode()
def test_tiled_and_padded_exact_prefix():
    torch.manual_seed(999)
    with installed():
        models = load_config("configs/silver_pilot.json")["models"]
        count = 0
        x = torch.randn(117, 2)
        x[:, -1] = 0.24
        for spec in models.values():
            net = build_model(TASK, spec, 16).eval()
            if getattr(net, "view", None) == "token":
                torch.testing.assert_close(
                    token_forward(net, x[None], 19), net(x[None]), atol=2e-6, rtol=1e-5
                )
                count += 1
            for length in (64, 0):
                result = stitch(predict(net, x, length), len(x), length)
                part = stitch(predict(net, x[:103], length), 103, length)
                np.testing.assert_allclose(result[: len(part)], part, atol=2e-6, rtol=1e-5)
        assert count >= 6


def test_paired_silver_with_missing_and_failed_id():
    from scripts.silver_scores import PAIRS, compare

    seeds = range(12)
    models = {m for pair in PAIRS for m in pair}
    bank = {
        (m, str(s), 0, k): dict(finite=True, volts=0.01 if m == "liquid" else 0.02, id_ok=True)
        for m in models
        for s in seeds
        for k in ("prefix", "tail")
    }
    rows, pairs = compare(bank, seeds)
    assert len(rows) == 9 and len(pairs) == 108
    assert [r["passes"] for r in rows] == [True] * 2 + [False] * 7
    bank["gru", "0", 0, "tail"]["finite"] = False
    bank["swiglu", "2", 0, "tail"]["id_ok"] = False
    rows, _ = compare(bank, seeds)
    assert rows[0]["p_holm"] == 1 and rows[0]["valid"] == 11
    assert rows[1]["joint_id"] == 11 and rows[1]["p_holm"] < 0.05
    assert not any(r["passes"] for r in rows)
