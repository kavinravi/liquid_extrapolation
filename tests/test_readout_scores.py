from itertools import product

import numpy as np
import pytest

from scripts.readout_contrasts import SEEDS, SECTIONS, METHODS, compute
from scripts.readout_scores import decompose


def test_switch_is_primary_and_id_vetoes_both_signs():
    def case(panel, model, seed):
        poor = panel == "weak" and model == "shear" and seed == SEEDS[-1]
        return dict(
            id_ok=not poor,
            first=True,
            id=0.1,
            zero_id=1.0,
            switch=0.2 if model in ("shear", "gru") else 0.6,
            short=9 if model == "shear" else 0,
            zero_switch=0.8,
        )

    grid = {key: case(*key) for key in product(SECTIONS, METHODS, SEEDS)}
    tests, draws = compute(grid)
    assert len(tests) == 294 and len(draws) == 7056

    def result(p, m, c):
        (row,) = [r for r in tests if (r["panel"], r["model"], r["control"]) == (p, m, c)]
        return row

    r = result("full", "shear", "swiglu")
    assert r["design"] == "switch" and r["both"] and r["direction"] == 1
    assert r["zero"] == pytest.approx(0.8, abs=2e-16)
    assert r["benefit"] == pytest.approx(0.4)
    assert result("full", "liquid", "gru")["direction"] == -1
    assert result("full", "shear", "gru")["raw_p"] == 1
    r = result("weak", "shear", "swiglu")
    assert not r["both"] and r["qualified"] == 23 and r["p_holm"] == 1
    grid.popitem()
    with pytest.raises(ValueError, match="Incomplete"):
        compute(grid)


def test_known_two_world_floor():
    pred = np.array([[2.0, 4.0], [2.0, 4.0]])
    truth = np.array([[1.0, 3.0], [-1.0, 1.0]])
    assert decompose(truth, pred, True) == (5.0, 1.0, 4.0)
    assert decompose(truth, pred, False) == (5.0, 0.0, 5.0)
    pred[1, 1] += 1e-12
    with pytest.raises(ValueError, match="diverged"):
        decompose(truth, pred, True)
