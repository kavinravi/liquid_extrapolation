"""Independent numerical check of every step in the decision certificate."""

import numpy as np
import pytest

from plants import advance
from scripts.four_bounds import THRESHOLD, certify, controls, decision, paired, quantize
from scripts.four_extract import PROGRAM
from scripts.transient_bound import UNITS


def test_extremes_and_hard_devices():
    configs = list(controls())
    configs.append(("mixed", [12500, -35000, 52000, -15500, 42420], 0.0))
    cases = list(certify([w for _, w, _ in configs]))
    for (name, values, _), r in zip(configs, cases, strict=True):
        b, *w = np.array(values) / UNITS
        a, h = np.meshgrid(np.linspace(0.4, 6, 561), np.r_[0, np.linspace(1, 3.6, 261)])
        a = a.ravel()
        h = h.ravel()
        a[0], h[0] = r["witness_a"], r["witness_b"]
        y = z = 0
        output = []
        for cmd in PROGRAM:
            y, z = advance("lag", y, z, cmd, 0, 0.325, a, h)
            output.append(np.where(h, y, z))
        target, direct = advance("lag", 0, 0, 1.0, 0, 2.4, a, h)
        err = np.array(w) @ np.array(output) - np.where(h, target, direct)
        noise = 0.005 * sum(abs(v) for v in w)
        truth = max(abs(err + b)) + noise
        raw = max(truth, abs(b) + np.ptp(err) / 2 + noise)
        assert r["lower"] - 1e-12 <= truth <= r["upper"] + 1e-12
        assert r["uncorrected_lower"] - 1e-12 <= raw <= r["uncorrected_upper"] + 1e-12
        assert r["sign"] * (err[0] + b) + noise >= r["lower"] - 1e-12
        if name == "designed":
            assert r["decision"] == "pass" and r["uncorrected"] == "fail"
            assert 0.047 < r["lower"] < r["upper"] < 0.048


def test_refuse_bad_inputs():
    assert decision(0, THRESHOLD) == "open"
    assert decision(THRESHOLD, THRESHOLD) == "fail"
    with pytest.raises(ValueError, match="precision"):
        list(certify([[1, 2, 10**10, 3, 4]]))
    with pytest.raises(ValueError, match="Invalid predictions"):
        quantize([np.inf] * 5)
    with pytest.raises(ValueError, match="Unmatched"):
        list(paired([dict(task="t", seed=1, model="m", grid="a", mode=0)]))
