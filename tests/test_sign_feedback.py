from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from scripts.sign_decoder import (
    PULSE,
    RADIUS,
    SCALE,
    STEPS,
    bisect,
    bounds,
    decode,
    interval,
    inverse,
)
from scripts.sign_feedback import LIMIT, PROBES, SENSORS, acquire, evaluate
from scripts.sign_witness import constants, groups


def test_integer_inverse_encloses_all_corners():
    g = interval(5 * SCALE // 4, 3 * SCALE // 2)
    b = interval(0, 5 * SCALE)
    for sign, size in product((-1, 1), (0, 1, SCALE // 117, RADIUS + PULSE)):
        z = sign * size
        lo, hi = (inverse(z, bounds(g), bounds(b), up) for up in (False, True))
        for gain, curve in product((g.lo, g.hi), (b.lo, b.hi)):
            x = Fraction(z, SCALE)
            square = x**2 / (gain**2 - curve * x**2)
            lower, upper = (lo, hi) if z <= 0 else (-hi, -lo)
            assert 0 <= lower <= upper
            assert Fraction(lower, SCALE) ** 2 <= square <= Fraction(upper, SCALE) ** 2


@pytest.mark.parametrize("sensor", SENSORS)
def test_decoder_needs_only_bits_and_actuator_uses_only_history(sensor):
    params = (0.545, 1.368, 0.46)
    a, diag = acquire(params, sensor, 42, True)
    assert diag["slack"] > 0 and len(a["noise"]) == 924 and len(a["pulse"]) == 1888
    assert np.abs(a["noise"]).max() <= 1 << 22
    groups = a["pulse"].reshape(4, -1)
    for (mode, x), bits, codes in zip(PROBES, a["signs"], groups, strict=True):
        for j in range(7):
            lo, hi = bisect(bits[:j])
            assert codes[j * 3 : j * 3 + 3].tolist() == [int(128 * x), 0, (lo + hi) // 2]
        assert codes[23] == bisect(bits[:7])[0]
        assert (codes[24::2] == 0).all()
        np.testing.assert_array_equal(codes[25::2], bits[7:])
    boxes, count = decode(a["signs"])
    assert count <= 64
    for b, p in zip(boxes, params, strict=True):
        assert b.lo <= p <= b.hi and b.estimate() == (p, True)
    coarse, _ = evaluate(params, a["signs"], 0, 0)
    assert coarse["covered"] and not coarse["unique"]


def test_native_error_budget_and_bad_transcripts():
    params = (0.61, 1.26, 0.66)
    a, diag = acquire(params, "uniform", 123, False)
    assert 0 < diag["worst_dynamic"] < LIMIT
    assert len(a["pair_bound"]) == 4 * (8 + STEPS)
    robust, _ = evaluate(params, a["signs"], STEPS, LIMIT)
    assert robust["covered"] and not robust["unique"]
    with pytest.raises(ValueError, match="Invalid disturbance"):
        decode(a["signs"], disturbance=-1)
    with pytest.raises(ValueError, match="sign sequences"):
        decode(a["signs"][:3])
    a["signs"][1, -1] = 0
    with pytest.raises(ValueError, match="sign bits"):
        decode(a["signs"])


def test_fixed_thresholds_and_worst_case_constants():
    info = constants()
    assert info["count"] == 5_242_881 and info["guaranteed_group"] == 5668
    observed = groups(0, 17, lambda x: (x > 2, x <= 9, x >= 17))
    assert [r[:2] for r in observed] == [(0, 2), (3, 9), (10, 16), (17, 17)]
