import numpy as np
import pytest

from alignment import FIELDS, POLICIES, installed
from harness import TASKS
from scripts.alignment_inputs import compare


def test_matching_and_counterexamples():
    seed = 17
    with installed():
        data = {
            (law, p): {
                k: (x.numpy(), y.numpy())
                for k, (x, y) in TASKS[f"align_{law}_{p}"]
                .batches(seed, 8, 256, case_seed=12)
                .items()
            }
            for law in FIELDS
            for p in POLICIES
        }
    results = {(r["policy"], r["split"]): r for r in compare(data, seed)}
    assert results["uniform", "train"]["changed"] == 0
    assert results["reverse", "train"]["changed"] > 0
    assert (
        results["uniform", "jump"]["changed"] == 4
    )  # Only the positive switch reaches the modified field.
    assert results["uniform", "inner"]["positions"] == 0
    x = data["cubic", "hold"]["train"][0]
    x[[0, 2], 9] = x[[2, 0], 9]
    with pytest.raises(AssertionError):
        compare(data, seed)
    x[[0, 2], 9] = x[[2, 0], 9]
    data["abs", "hold"]["short"][1][0, 0] += np.float32(0.1)
    with pytest.raises(AssertionError):
        compare(data, seed)
