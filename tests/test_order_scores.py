import numpy as np
import pytest
import torch

from harness import get_task
from orders import CASES, installed
from scripts.order_contrasts import contrasts
from scripts.order_scores import block, score


def test_unusable_adverse_and_incomplete_blocks():
    t = {"id": np.ones(10)}
    for value in [np.nan, np.inf, 12.0]:
        r = score({"id": np.full(10, value)}, t)["id"]
        assert r["capped"] == 1 and r["unusable"]
    rows = [
        dict(task=task, seed=seed, model=m, shift=k, capped=v, qualified="True")
        for task in CASES
        for seed in range(12)
        for k in ("id", "inside", "half", "mixed")
        for m, v in (
            ("phase", 0.1),
            ("cut10", 0.3),
            ("two", 0.6),
            ("full", 0.8),
            ("slow", 0.5),
            ("continuous", 0.6),
        )
    ]
    results, pairs = contrasts(rows, range(12), set())
    assert len(results) == 10 and len(pairs) == 120 and all(r["passes"] for r in results)
    rows[0]["qualified"] = "False"
    results, pairs = contrasts(rows, range(12), {"order1_noise/0/continuous"})
    assert sum(r["passes"] for r in results) == 6
    with pytest.raises(ValueError):
        contrasts(rows + [rows[0]], range(12), set())


def test_oversized_exact_scalar_model_and_missing_moments():
    with installed():
        bank = get_task("order1_clean").batches(61, 9, 32)
    b = np.tile(np.eye(9), (2, 2, 1, 1))
    b[..., :8, :8] *= 0.85
    b[..., 0, -1] = 0.2
    paths = {
        k: {t: y.numpy() for t, (_, y) in bank.items() if t != "train"}
        for k in ("rank8", "known", "gru", "liquid", "swiglu", "continuous")
    }
    with torch.no_grad():
        rows, details, phases, raw = block("order1_clean", 61, bank, paths, b)
    assert details["cut10"] == 1 and len(rows) == 119
    assert all(r["unusable"] for r in rows if r["model"] in ("two", "labels", "labels_phase"))
    assert len(phases) == 6
    assert np.isfinite(raw["phase_half"]).all()
