import numpy as np
import pytest

from scripts.voltage_contrasts import METRICS, contrasts, outcomes, robust


def test_normalization_precedes_subtraction_and_type_omission():
    a = np.array([1, 4, 7, 8])[:, None] * np.ones((4, 24))
    scale = np.array([2, 8, 7, 4])[:, None]
    metrics = outcomes(a / scale)
    assert metrics.shape == (7, 24)
    np.testing.assert_array_equal(metrics[:, 0], [0.5, 0.5, 1.0, 2.0, 0.0, 0.5, -1.0])
    g = np.full(24, 0.5)
    g[5:8] = -20
    stats = robust(g)
    assert stats["max_type"] == 0.5 and stats["max_omit"] < 0 and stats["devices"] == 21


def test_fixed_experiment_decisions_and_both_directions():
    e = np.full((24, 4, 24), 10.0)
    cases = dict(first=e, second=e + 5, better=e - 4)
    cases["few"] = np.where(np.arange(24) < 15, e + 8, e - 1)
    cases["type"] = np.where(np.isin(np.arange(24), [5, 6, 7]), e + 40, e - 0.01)
    cases["small"] = e + 1.4
    cases["unqualified"] = e + 9
    cases.update({str(i): e for i in range(37 - len(cases))})
    passed = {k: np.ones(24, bool) for k in cases}
    passed["unqualified"][0] = False
    rows = contrasts(cases, passed, np.ones((4, 24)) * 100)
    assert len(rows) == 4662 and {r["metric"] for r in rows} == set(METRICS)
    by = {
        r["control"]: r
        for r in rows
        if r["metric"] == "novel" and r["model"] == "first"
    }
    assert by["second"]["direction"] == 1 and by["better"]["direction"] == -1
    assert by["second"]["normalized"] == pytest.approx(0.05)
    assert by["unqualified"]["p"] == 1
    for k in ("small", "few", "type", "unqualified"):
        assert by[k]["direction"] == 0
