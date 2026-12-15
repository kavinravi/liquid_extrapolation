import numpy as np
from scripts.action_execution import check_gap, search
from scripts.action_weights import earliest


def test_pure_wait_witness():
    table = [[0, 1]] * 3
    colors = [0, 1]
    w = [[[0.0, 1.0], [0.0, 1.0]]] * 3
    b = [[1.0, 0.0], [0.0, 1.0]]
    wrong = search(w, b, table, colors)
    assert wrong["proved"] and wrong["sequence"] == [0, 0]
    assert not check_gap(w, b, 1, table, colors, [1, 0])["proved"]


def test_first_failure(tmp_path):
    (tmp_path / "data").mkdir()
    y = np.zeros((2, 3), dtype=int)
    x = np.zeros((2, 3, 6))
    x[:, 0, 0] = 1
    x[:, 1:, 4] = 1
    np.savez(tmp_path / "data/test.npz", x=x, y=y)
    pred = np.eye(2)[y]
    pred[0, 2] = pred[1, 1] = [0, 1]
    np.savez(tmp_path / "predictions.npz", id=pred)
    row = {"data": {"id": {"key": "test"}}}
    assert earliest(tmp_path, row, tmp_path) == (1, "id", 1, [0, 2], 0, 1)
