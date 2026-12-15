import numpy as np
import torch

from harness import TASKS, build_model
from harness.evaluation import predict
from scripts.rollout_cost import measure, response


def test_timed_rollout_and_replay():
    torch.manual_seed(831)
    task = TASKS["switching"]
    x, y = task.batches(11, 5)["dt2"]
    spec = dict(factory="hybrids.cells:hybrid", kwargs=dict(kind="LowRank"))
    model = build_model(task, spec, 16).eval()
    expected = predict(model, task, {"dt2": (x, y)}, "cpu", 5)
    for n in (1, 2, 3):
        p = response(model, x, n).numpy()
        if n != 2:
            np.testing.assert_array_equal(p, expected["dt2_path" if n == 1 else "dt2_fine"])
        x2 = x.clone()
        x2[:, 1:, 0] += 2
        np.testing.assert_array_equal(p, response(model, x2, n).numpy())
    y, row = measure(model, x[:2], 1, "cpu")
    assert row["ms"] == np.median([row[f"ms_{j}"] for j in range(2, 9)])
    np.testing.assert_array_equal(y, response(model, x[:2], 1).numpy())
