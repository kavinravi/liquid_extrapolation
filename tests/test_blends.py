import numpy as np
import pytest
import torch

from basisfit import Basis
from blends import READOUTS, GRIDS, installed, summary
from contexts import KINDS, META, Prompt, episodes
from harness import TASKS, evaluation
from harness.tasks import validate_bank


@pytest.mark.parametrize("kind", KINDS)
def test_unseen_readouts_are_never_training_inputs(kind):
    with installed():
        task = TASKS["blend_" + kind]
        bank = task.batches(77, 16, train_size=8, case_seed=89)
        validate_bank(task, bank)
        torch.testing.assert_close(
            bank.pop("train"), episodes(kind, 77, 8, True), rtol=0, atol=0
        )
        assert set(bank) == set(GRIDS)
        for k, v in episodes(kind, 89, 16).items():
            torch.testing.assert_close(bank[k], v, rtol=0, atol=0)
        a, y = bank["longer"]
        b, z = bank["second"]
        mask = np.ones(a.shape[-1], dtype=bool)
        mask[2:META:4] = False
        for k in ("second", "mean", "difference", "gain", "rates"):
            x, t = bank[k]
            assert torch.equal(x[..., mask], a[..., mask])
            assert torch.equal(x[::2, ..., mask], x[1::2, ..., mask])
            assert not torch.equal(x[..., ~mask], a[..., ~mask])
            assert not torch.equal(y, t)
            if k in READOUTS:
                first_weight, second_weight = READOUTS[k]
                assert torch.equal(
                    first_weight * a[..., ~mask] + second_weight * b[..., ~mask],
                    x[..., ~mask],
                )
                assert torch.equal(first_weight * y + second_weight * z, t)
        truth = {k: v.numpy() for k, (_, v) in bank.items()}
        stats = summary(truth, truth)
        assert stats["gain"]["floor"] == pytest.approx(3 * stats["longer"]["floor"])
        assert stats["difference"]["max_defect"] < 2e-7
        with pytest.raises(ValueError, match="target"):
            summary(truth, truth | {"difference": truth["mean"]})


def test_additivity_and_blind_bound_at_evaluation():
    with installed():
        task = TASKS["blend_lag"]
        bank = task.batches(55, 24)
        model = Basis(task, 12, spec="liquid")
        out = evaluation.evaluate(model, task, bank=bank)
        for k in READOUTS:
            assert out.metrics[k]["max_defect"] < 3e-6
        a = out.metrics
        assert a["mean"]["rmse"] ** 2 + a["difference"]["rmse"] ** 2 == pytest.approx(
            0.5 * (a["longer"]["rmse"] ** 2 + a["second"]["rmse"] ** 2)
        )
        blind = Prompt(task, 12, spec="gru", blind=True)
        out = evaluation.evaluate(blind, task, bank=bank)
        for k, m in out.metrics.items():
            assert m["rmse"] >= m["floor"] - 1e-7
            if k in (*READOUTS, "second", "rates"):
                np.testing.assert_array_equal(
                    out.predictions[k], out.predictions["longer"]
                )
