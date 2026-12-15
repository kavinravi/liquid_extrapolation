import numpy as np
import pytest
import torch

from extension import structured
from scripts.partition import DEVIATIONS, cases, score, summarize


@pytest.mark.parametrize("task", ["switching", *structured.SYSTEMS])
def test_same_trajectory(task):
    bank, y, check = cases(task, seed=77)
    assert check["reference_max"] < 3e-6
    assert y.shape == (48, 8, 1)
    for n in DEVIATIONS:
        a = bank[f"{n}a"].unflatten(1, (8, 3))
        assert (a[:, :, :, :-1] == bank["coarse"][:, :, None, :-1]).all()
        expected = torch.tensor([0.24 - n / 100, 0.24, 0.24 + n / 100]).expand(48, 8, 3)
        torch.testing.assert_close(a[..., -1].sort(-1).values, expected)
        if n:
            assert torch.equal(bank[f"{n}b"], a.flip(2).flatten(1, 2))
    perfect = {k: np.repeat(y, 1 if k == "coarse" else 3, axis=1) for k in bank}
    result = score(perfect, y)
    assert all(not any(r.values()) for r in result.values())
    perfect["20b"][:, 2::3] += 2
    assert score(perfect, y)[20]["error"] == pytest.approx(2**0.5)


def test_paired_spread():
    rows = [
        dict(
            task="switching",
            model=m,
            seed=s,
            spread=d,
            error=(1 if not m else -1) * d / 100 + 1,
            order=0,
            deviation=0,
        )
        for s in range(12)
        for m in (0, 1)
        for d in (4, 20)
    ]
    _, contrasts = summarize(rows, 12)
    assert [r["reliable"] for r in contrasts] == [True, False]
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[1:], 12)
