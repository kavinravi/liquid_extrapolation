import pytest
import torch

from harness import TASKS
from scripts.span_summary import FIELDS, GRIDS, verify_scores
from spans import EDGES, installed, summarize


@pytest.mark.parametrize("law", ("exchange", "valve", "lag", "direct"))
def test_irregular_twin_scores(law):
    with installed():
        task = TASKS["blend_" + law]
        bank = task.batches(113, 12, case_seed=153411)
    targets = {g: y.numpy() for g, (x, y) in bank.items()}
    assert set(targets) == set(GRIDS)
    for k in EDGES:
        below = bank["below" + str(k)][0]
        above = bank["above" + str(k)][0]
        assert torch.equal(above[..., :-1], below[..., :-1])
        torch.testing.assert_close(
            above[..., -1] - below[..., -1], torch.full_like(above[..., -1], 0.0002)
        )
    scores = summarize(targets, targets)
    values = {name: scores[g][m] for (g, m), name in FIELDS.items()}
    levels = {}
    values["passed"] = 1
    verify_scores(values, levels)
    assert values["spread_beats_bound"] == 1 and values["growth"] == 0
    for k in EDGES:
        change = values[f"above{k}_true_change"]
        assert 0 < change < 0.001 and values[f"above{k}_change"] == change
    with pytest.raises(ValueError, match="panel"):
        verify_scores(values | {"above2_true_change": 0.0}, levels)
    with pytest.raises(ValueError, match="pair"):
        verify_scores(values | {"uniform_rmse": 1}, levels)
