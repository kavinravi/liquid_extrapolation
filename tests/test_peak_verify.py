from fractions import Fraction as F

import numpy as np
import pytest

from scripts.peak_verify import certify, check
from scripts.peak_intervals import UNIT
from latching.data import TESTS


def ideal():
    a = np.zeros((2, 9, 79), np.int64)
    for i, (d, _, _) in enumerate(TESTS.values()):
        m = d + 1
        a[i, 1, :3] = [UNIT, UNIT, 0]
        for j in range(-m, m + 1):
            lo, hi = max(0, j) * UNIT, min(m, m + j) * UNIT
            q = j + m
            a[i, 1, 3 + 4 * q : 7 + 4 * q] = [
                lo // m,
                hi // m,
                -(-lo // m),
                -(-hi // m),
            ]
    return a


def test_independent_rollout_and_gates():
    a = ideal()
    raw = {"four": 1 / 32, "eight": 1 / 64}
    for passed in (False, True):
        r = certify(a, 1, passed, raw)
        for k, e in raw.items():
            assert e <= r[k + "_upper"] <= e + 1 / UNIT
            assert r[k + "_pass"] == int(passed)
        for k in ("grid", "continuous"):
            assert r[k + "_robust_pass"] == int(passed)
            assert r[k + "_robust_upper"] < F(1, 18)
    with pytest.raises(ValueError, match="above"):
        certify(a, 1, True, raw | {"four": 0.3})
    a[0, 0, -1] = 13
    with pytest.raises(ValueError, match="panel"):
        certify(a, 1, True, raw)


def test_replay_margin():
    scores = {"id": 0.4, "eight": 0.081, "eight_clean": 0.03}
    ref = {"id": 0.4, "eight_robust": 0.08099, "eight_clean": 0.03}
    check(scores, ref, 1.1e-5)
    with pytest.raises(ValueError, match="inconsistent"):
        check(scores, ref, 1e-7)
    with pytest.raises(ValueError, match="drift"):
        check(scores, ref, 2e-4)
