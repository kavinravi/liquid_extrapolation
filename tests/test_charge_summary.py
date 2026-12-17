"""No crossing is attributed to a fixed clock or a failed ID fit."""

import numpy as np
import pytest
import torch

from capacitance.data import evaluate
from scripts.charge_measure import scores
from scripts.charge_summary import variants, targets, untrained


def test_controls_and_eligibility():
    bank = evaluate(np.random.default_rng(28001), 19)
    truth, floor = targets(bank)
    controls = untrained(bank, truth, floor)
    assert len(controls) == 8
    for r in controls:
        if r["model"] == "cubic":
            assert r["passed"] and r["rmse"] < 1e-5
            assert r["single_both"] >= 18 and r["bank_any"] > 9
        if r["model"].endswith("smooth") or r["model"] == "constant_flow":
            assert r["single_up"] == r["single_down"] == 0
    y, p = truth
    for gate in [True, False]:
        res = scores(y, p.reshape(8, -1).T, truth, floor, gate)
        assert res["rmse"] == 0
        assert res["single_both"] == gate * (floor[0] > 1e-5).all(axis=0).sum()
        assert res["bank_any"] == gate * (floor[1] > 1e-5).any(axis=0).sum()
    with pytest.raises(ValueError):
        scores(y, p[:8], truth, floor, True)


def test_fixed_table_and_head():
    n = 4
    bank = evaluate(np.random.default_rng(27011), n)
    values = torch.linspace(0.1, 2, n)[:, None].numpy()
    table = np.repeat(values, 16, axis=1)
    t = np.zeros((n, 8))
    t[:, 0] = 0.3
    t[:, 4] = 1.7
    predictions = list(variants(bank, table, t))
    assert len(predictions) == 13
    _, _, program, pulse = predictions[0]
    for rule, steps, v, w in predictions:
        if rule == "blind":
            assert steps == 1 and not np.allclose(pulse, w)
        else:
            np.testing.assert_allclose(v, program, atol=1e-12)
            np.testing.assert_allclose(w, pulse, atol=1e-12)
    np.testing.assert_allclose(pulse[:, 0], 0.3)
    np.testing.assert_allclose(pulse[:, 4], 1.7)
