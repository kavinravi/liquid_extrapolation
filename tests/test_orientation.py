import pytest
import torch

from displacements import installed
from harness import TASKS
from keyed import SIZE
from orientation import base, model
from scripts.displacement_precision import gradient


@pytest.mark.parametrize("kind", ["swiglu", "gru", "liquid", "hybrid"])
def test_output_interventions(kind):
    with installed():
        task = TASKS["pulses_line"]
        bank = task.batches(17247, 4, 16, case_seed=17221)
        x = bank["id"][0]
        probe = torch.zeros(2, SIZE + 1, 2)
        probe[:, -1, :] = torch.tensor([[0.5, 4 / 3], [-0.5, 4 / 3]])
        for seed in (17472, 17213):
            torch.manual_seed(seed)
            ref = base(task, 32, kind=kind)
            a, b = ref.net(probe)[:, -1, 0]
            for policy in ("zero", "flip", "skip"):
                torch.manual_seed(seed)
                m = model(task, 32, kind=kind, policy=policy)
                assert sum(p.numel() for p in m.parameters()) == sum(
                    p.numel() for p in ref.parameters()
                )
                torch.testing.assert_close(m.read(x), ref.read(x), atol=0, rtol=0)
                if policy == "zero":
                    assert torch.count_nonzero(m(x)) == 0
                    assert gradient(m, bank["train"], 16)[1] == 0
                elif policy == "flip":
                    c, d = m.net(probe)[:, -1, 0]
                    assert c >= d
                    torch.testing.assert_close(m(x), ref(x) if a >= b else -ref(x), atol=0, rtol=0)
                else:
                    torch.testing.assert_close(m(x), ref(x) + ref.read(x), atol=0, rtol=0)
