import numpy as np
import pytest

from harness import TASKS
from scripts.volume_scores import analyze_model, bank_data, conditional, evaluate_model, identify
from volume import LAWS, Clock, installed, reference


@pytest.mark.parametrize("law", LAWS)
def test_training_recovery_and_oracle(law):
    with installed():
        original = TASKS["volume_" + law].batches(1725, 7, 8)
    x, y = original["train"]
    params, trace, info = identify(x.numpy(), y[:, :, 0].numpy(), law)
    assert info["success"] and info["calls"] == len(trace)
    assert info["train"] < 1e-6
    np.testing.assert_allclose(params, [2, 0.6, 3][: len(params)], atol=1e-5, rtol=0)
    data, truth = bank_data(original, law)
    guess = {k: y for k, (_, y) in data.items()}
    paths = {}
    rows = analyze_model(data, guess, lambda v: reference(v, law), truth, {}, paths)
    assert len(rows) == 9 and all(r["conditional"] == r["worst"] == 0 for r in rows)
    x, y = data["id"]
    with pytest.raises(ValueError, match="Inconsistent"):
        conditional(x, y * 0, truth["id"], truth["id"][0], {}, "id")


@pytest.mark.parametrize("kind", ["token_gru", "local", "abs", "cubic"])
def test_score_witness(kind):
    import torch

    with installed(), torch.inference_mode():
        original = TASKS["volume_abs"].batches(15, 9)
        data, truth = bank_data(original, "abs")
        net = Clock(kind, 16).eval()
        pred, speed = evaluate_model(net, data, 4, "cpu")
        paths = {}
        rows = analyze_model(data, pred, speed, truth, {}, paths)
        assert all(r["conditional"] <= r["worst"] + 1e-10 for r in rows)
        x = data["four"][0].copy()
        x[..., 1] = paths["four_signs"]
        witness = net(torch.from_numpy(x)).numpy()[:, :, 0]
        np.testing.assert_allclose(witness, paths["four_witness_prediction"], atol=5e-6)
