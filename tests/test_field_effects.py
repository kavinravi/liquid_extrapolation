"""Material effects are paired before averaging, including the leave-one-out test."""

from itertools import product
import numpy as np
import pytest
from scripts.field_effects import MATERIALS, claim, effect, compare


def test_sensitivity():
    assert claim([0.15, 0.15, 0.15, 0.15])["pass_effect"]
    assert not claim([-0.01, 0.18, 0.19, 0.2])["pass_effect"]
    d = claim([0.05, 0.05, 0.10, 0.4])
    assert d["mean"] == pytest.approx(0.15)
    assert d["min_omit"] == pytest.approx(0.2 / 3)
    assert not d["pass_effect"]
    for wrong in ([1, 2, 3], [1, 2, 3, 0], [2, 3, 4, np.nan]):
        with pytest.raises(ValueError):
            effect(np.ones(4), wrong)


def test_fixed_claim_requires_all_qualifications():
    vals = {}
    for i, m in enumerate(MATERIALS):
        for b, k in product(("dense", "fast"), ("linear", "positive")):
            value = (0.8 if b == "fast" and k == "positive" else 1.0) * (i + 1)
            vals[b, m, 32, k, 0.0001] = dict(measure=value, passed=1)

    def rows():
        return list(compare(vals, 32, 0.0001, "linear", "measure"))

    a, b, d = rows()
    assert a["mean"] == d["mean"] == pytest.approx(0.2)
    assert a["passes"] == d["passes"] == 1 and b["passes"] == 0
    vals["dense", "FEC007", 32, "positive", 0.0001]["passed"] = 0
    a, b, d = rows()
    assert a["passes"] == 1 and d["passes"] == 0 and d["eligible"] == 0
