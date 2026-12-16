import pytest
from scipy.stats import t

from scripts import hold_contrasts as h


def test_hold_families():
    methods, seeds = h.design()
    assert len(seeds) == 24
    assert len(set(h.retro.hypotheses(methods))) * 4 == 31640
    assert len(h.METHODS) * len(h.COPIES) * 4 == 48


def test_comparison_uses_original_repetitions_with_simultaneous_interval():
    _, seeds = h.design()
    m = h.METHODS[0]
    d = {}
    for i, s in enumerate(seeds):
        d["lag", m, s] = dict(passed=1, eight_rmse=0.07, repeat_eight_rmse=1)
        d["lag", h.BASE, s] = dict(
            passed=1, eight_rmse=0.2, repeat_eight_rmse=0.07 + 0.002 * (-1) ** i
        )
    r = h.repetition("lag", m, "eight", d, seeds)
    assert r["equivalent"] == 1
    assert r["reference"] == pytest.approx(0.07)
    assert r["high"] == pytest.approx(t.ppf(1 - 0.05 / 96, 23) * 0.002 / 23**0.5)
    d["lag", h.BASE, seeds[0]]["passed"] = 0
    assert h.repetition("lag", m, "eight", d, seeds)["equivalent"] == 0
