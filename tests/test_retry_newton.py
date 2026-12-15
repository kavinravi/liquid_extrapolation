import numpy as np
from scripts.retry_newton import flags, summarize


def test_recovery_then_loss_and_permanent_failure():
    norm = np.full((4, 3, 2), np.sqrt(2))
    y = np.full_like(norm, 0.5)
    y[1:3, 0, 1] = 0.0
    y[2:, 1, 1] = 0.0
    norm[0, 0, 1] = 1e9
    norm[0, 1, 0] = 1e40
    norm[0, 2, 1] = np.inf
    original = flags(norm, y, 1e6)
    assert original[-1].tolist() == [[False, True], [True, True], [False, True]]
    prior = {}
    for i in range(4):
        key = f"x_newton{i + 1}"
        prior[key] = y[i]
        prior[key + "_failed"] = original[i]
    goal = np.zeros((3, 2))
    rows, out = summarize(y, norm, goal, goal, (2,), prior, "x")
    assert out["finite_first"].tolist() == [[0, 0], [0, 0], [0, 1]]
    assert rows[-1]["recovered"] == 1 and rows[-1]["temporary"] == 1
    assert rows[-1]["ever"] == 2 and rows[-1]["stable"] == 1
    assert rows[7]["recovered"] == 0 and rows[7]["ever"] == 1
