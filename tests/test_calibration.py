import pytest
import torch

from aliasing import installed
from calibration import calibrate, clipped
from harness import get_task
from scripts.clock_queries import extract
from scripts.time_input import apply, fit_steps
from time_input import standardize


def test_calibration_and_bounded_time_control():
    with installed():
        task = get_task("clock_high")
        bank = task.batches(2701, 12, 64)
        net = standardize(task, 16, model="liquid").eval()
        bound = clipped(task, 16, model="liquid").eval()
    bound.load_state_dict(net.state_dict())
    x = bank["train"][0]
    assert torch.equal(bound(x), net(x))
    x = bank["half_high"][0]
    clipped_x = x.clone()
    clipped_x[..., -1] = task.dt_scale * 33 / 32
    assert torch.equal(bound.embed(x), net.embed(clipped_x))
    assert not torch.equal(bound(x), net(clipped_x))
    with pytest.raises(ValueError):
        calibrate(task, net.train())
    w = fit_steps(*bank["train"])

    class Oracle(torch.nn.Module):
        def forward(self, x):
            return apply(w, x).float()

    teacher = Oracle().eval()
    student, maps = calibrate(task, teacher)
    assert torch.equal(maps, extract(teacher)["self"][-1])
    torch.testing.assert_close(student.matrices().double(), w, atol=2e-7, rtol=0)
    for shift in ("near", "half", "double"):
        x, y = bank[shift + "_high"]
        torch.testing.assert_close(student(x), y, atol=5e-6, rtol=0)


def test_calibrated_decision_checks_both_controls_and_mild_shift():
    from scripts.calibration_scores import paired

    rows = [
        dict(
            model=m,
            cohort=cohort,
            seed=seed,
            shift=shift,
            qualified=(m != 1 or cohort != "clip") and (m != 2 or cohort != "maps"),
            joint=1 if cohort == "maps" else 0.5 if m == 3 and shift == "near" else 2,
        )
        for m in range(5)
        for cohort in ("clip", "maps")
        for seed in range(12)
        for shift in ("near", "half")
    ]
    tests = paired(rows, range(5), range(12))
    assert [t["passes"] for t in tests] == [True, False, False, False, True]
    with pytest.raises(ValueError):
        paired(rows * 2, range(5), range(12))
