import math
from fractions import Fraction
import numpy as np
import pytest

from resonance import law
from scripts.rounding_twins import position
from scripts.excitation import cell, collect, infer, Interval, point


def test_rational_rounding_and_intersections():
    for v in (1.0, -0.5, 0.0, 0.125):
        b = cell(v)
        assert b.lo < v < b.hi
    assert point(-1) * Interval(Fraction(3), Fraction(5)) == Interval(Fraction(-5), Fraction(-3))
    assert point(2).sqrt().lo ** 2 < 2 < point(2).sqrt().hi ** 2
    assert point(1).estimate() == (1.0, True)
    assert not Interval(Fraction(1), Fraction(math.nextafter(1, 2))).estimate()[1]
    with pytest.raises(ArithmeticError):
        point(1).meet(point(2))
    with pytest.raises(ArithmeticError):
        point(1) / cell(0)


def test_only_the_recorded_responses_are_needed():
    params = law(6480, True)
    for active in [False, True]:
        trials = []

        def sensor(x):
            trials.append(x.copy())
            y = position(params, x).astype(np.float32)
            y[:2] = np.nan
            return y

        data = collect(sensor, active)
        assert len(trials) == 12 and sum(map(len, trials)) == 52
        for stage in ["one", "two", "three"] if active else ["passive"]:
            bounds = infer(data, stage)
            for true, box in zip(params, bounds, strict=True):
                assert box.lo <= true <= box.hi
            if stage == "three":
                assert [b.estimate() for b in bounds] == [(v, True) for v in params]
        if active:
            a, b, c = trials[:3]
            assert b[2, 0] == -np.float32(position(params, a)[2])
            assert c[4, 0] == -np.float32(position(params, b)[4])
