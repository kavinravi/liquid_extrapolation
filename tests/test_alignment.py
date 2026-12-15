import numpy as np
import pytest
import torch

from alignment import FIELDS, POLICIES, installed
from harness import TASKS
from harness.evaluation import score
from harness.tasks import validate_bank
from pulses.systems import C, H, solve


@pytest.mark.parametrize("law", FIELDS)
def test_labels_and_matched_commands(law):
    with installed():
        records = {}
        for policy in POLICIES:
            task = TASKS[f"align_{law}_{policy}"]
            bank = task.batches(817, 8, 128, case_seed=348)
            validate_bank(task, bank)
            test = task.batches(144, 8, case_seed=348)
            assert "train" not in test
            for k, (x, y) in test.items():
                assert torch.equal(x, bank[k][0]) and torch.equal(y, bank[k][1])
                if records:
                    assert torch.equal(x, records["uniform"][k][0])
                    assert torch.equal(y, records["uniform"][k][1])
            records[policy] = bank
        a, b = records["uniform"]["train"]
        h, hy = records["hold"]["train"]
        v, vy = records["reverse"]["train"]
        for x, y in [(h, hy), (v, vy)]:
            assert torch.equal(x.sort(0).values, a.sort(0).values)
            assert torch.equal(x[1::2], a[1::2]) and torch.equal(y[1::2], b[1::2])
        assert torch.equal(v[:, :22], h[:, :22]) and torch.equal(v[:, -1], h[:, -1])
        assert torch.equal(vy[:, :22], hy[:, :22]) and not torch.equal(vy[:, 22], hy[:, 22])
        jump, y = bank["jump"]
        assert jump.shape == (8, 33, 2) and (jump[..., 1] == H).all()
        assert (jump[:, -1, 0] * jump[:, 0, 0] < 0).all()
        assert torch.equal(bank["short"][0], jump[:, -17:])
        assert torch.equal(bank["faster"][0][:, :-1], jump[:, :-1])
        drive = jump[:, 0, 0].double().numpy()
        switch = jump[:, -1, 0].double().numpy()
        r, _ = solve(drive, 4, FIELDS[law])
        for key, t in [("jump", H), ("faster", H / 4)]:
            _, avg = solve(switch - drive + r, t, FIELDS[law])
            np.testing.assert_allclose(
                bank[key][1][:, -1, 0], C * (switch - avg), atol=6e-8, rtol=0
            )
        p = {k: y.numpy().copy() for k, (_, y) in test.items()}
        p["jump"][:, -1, 0] += 0.25
        result = score(task, bank, p)
        assert result.id_ok and result.primary == pytest.approx(0.25)
        assert result.metrics["jump"]["rmse"] == pytest.approx(0.25 / np.sqrt(33))
