import numpy as np
import pytest
import torch

from harness import TASKS
from harness.tasks import validate_bank
from plants import LAWS
from scheduling import decisions, installed, measure


@pytest.mark.parametrize("law", LAWS)
def test_schedule_budget_reachability_and_subdivision(law):
    with installed():
        task = TASKS["schedule_" + law + "_hidden"]
        bank = task.batches(70301, 12, 9)
        validate_bank(task, bank)
        x, y = bank["choose_longer"]
        same = x.reshape(12, 6, 11, -1)
        prefix = same[:, :, :8]
        assert torch.equal(prefix, prefix[:, :1].expand_as(prefix))
        order = same[:, :, 8:, 1]
        assert all(len(torch.unique(group, dim=0)) == 6 for group in order)
        time = same[:, :, 8:, -1]
        assert torch.equal(time, time[:, :1, :1].expand_as(time))
        levels = order.sort(2).values
        assert torch.equal(levels, levels[:, :1].expand_as(levels))
        for k in ("equal", "uneven"):
            a, b = bank["choose_" + k]
            torch.testing.assert_close(a[:, :8], x[:, :8])
            torch.testing.assert_close(
                a[:, 8:, 1:-1], x[:, 8:, 1:-1].repeat_interleave(2, 1)
            )
            torch.testing.assert_close(
                a[:, 8:, -1].reshape(-1, 3, 2).sum(-1), x[:, 8:, -1]
            )
            assert torch.equal(b[:, 9::2], y[:, 8:])
            scores = measure(b, b, b)
            assert scores["regret"] == scores["absolute"] == scores["outside"] == 0
        v = TASKS["schedule_" + law + "_visible"].batches(70301, 12)
        assert torch.equal(v["choose_longer"][1][..., :1], y)


def test_choice_loss_is_counterfactual_and_permutation_invariant():
    y = torch.arange(6, dtype=torch.double)
    assert decisions(y, y)["missed"] == 0
    p = y.roll(1)
    r = decisions(p, y)
    assert r["missed"] == r["outside"] == 1
    assert r["regret"] == pytest.approx(1 / 3)
    assert r["absolute"] == pytest.approx(10 / 6)
    for perm in (np.array([4, 2, 3, 1, 0, 5]), np.arange(6)):
        assert decisions(p[perm], y[perm]) == pytest.approx(r)
    tie = decisions(0 * p, y)
    assert tie["missed"] == pytest.approx(5 / 6)
    assert tie["regret"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        decisions(p, 0 * y)
    with pytest.raises(ValueError):
        decisions(p * float("nan"), y)
