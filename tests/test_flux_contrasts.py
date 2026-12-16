"""The material panel is fixed. Draws are the repeated training unit."""

from collections import Counter
from math import log

import numpy as np
import pytest

from harness.plan import assignment
from scripts.flux_contrasts import (
    COHORTS,
    TASKS,
    SEEDS,
    RMS,
    METRICS,
    FIXED,
    transform,
    contrasts,
)


def test_balanced_trials():
    assert len(set(TASKS)) == 8 and len(set(SEEDS)) == 24
    for f in COHORTS.values():
        assert Counter(assignment(t, s, 4) for s in range(f, f + 6) for t in TASKS) == {
            i: 12 for i in range(4)
        }


def test_logged_ratios_sign_ties_qualification_and_omissions():
    base = np.full((2, 4, 24, len(METRICS)), 0.5)
    a = base.copy()
    a[1, ..., : len(RMS)] *= 0.8
    a[1, ..., len(RMS) :] -= 0.08
    opposed = a.copy()
    opposed[1, 2] = 0.51
    concentrated = base.copy()
    concentrated[1, :3] = 0.49
    concentrated[1, 3] = 0.02
    values = {
        "target": a,
        "control": base,
        "negative": opposed,
        "concentrated": concentrated,
        "invalid": a,
    }
    values.update({k: base for k in (*FIXED, *map(str, range(19)))})
    passed = {k: np.ones((2, 24), bool) for k in values}
    passed["invalid"][0, 3] = False
    result = contrasts(values, passed)
    assert len(result) == 15228
    index = {(r["model"], r["control"], r["metric"], r["band"]): r for r in result}

    def row(a, b, tag="fast", k="coarse_rmse"):
        return index[a, b, k, tag]

    assert row("target", "control", "dense")["direction"] == 0
    for band in ("fast", "difference"):
        r = row("target", "control", band)
        assert r["direction"] == 1 and r["benefit"] == pytest.approx(log(1.25))
        assert r["reduction"] == pytest.approx(0.2) and r["wins"] == 24
        assert row("target", "control", band, "balanced")["benefit"] == pytest.approx(
            0.08
        )
    assert row("control", "invalid")["direction"] == -1
    assert row("control", "invalid", "difference")["direction"] == 0
    assert row("control", "negative")["direction"] == 0
    assert row("control", "concentrated")["direction"] == 0
    with pytest.raises(ValueError):
        transform(np.zeros_like(base))
