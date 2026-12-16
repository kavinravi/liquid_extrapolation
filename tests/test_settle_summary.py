import pytest
import torch

from harness import TASKS, evaluation
from scripts.settle_summary import CHECKS, validate
from settling import installed, Settling


@pytest.mark.parametrize("unit", [True, False])
def test_settling_metrics(unit):
    torch.manual_seed(21)
    with installed():
        task = TASKS["settle_valve"]
        model = Settling(task, 24, cell="lag", anchor=True, unit=unit)
        bank = task.batches(5, 6)
        out = evaluation.evaluate(model, task, bank=bank)
        row = {col: out.metrics[g][k] for (g, k), col in CHECKS.items()}
        row["passed"] = int(row["id_rmse"] < 0.5 * row["id_zero"])
        validate(row, unit)
        row["eight_gain_max_residual"] = 0.05
        with pytest.raises(ValueError, match="correction"):
            validate(row, unit)
