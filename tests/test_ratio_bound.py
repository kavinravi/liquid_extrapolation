from itertools import product

import numpy as np
import pytest
from scipy.special import gammainc

from scripts.ratio_bound import BOX, MARGIN, Q, certificate, margins, step


@pytest.mark.parametrize("k", [1, 2, 3])
def test_rational_enclosure_and_continuous_box(k):
    for i in range(1, 401):
        a, b = step(k, Q(i, 100))
        v = gammainc(k, i / 100)
        assert float(a) - 1e-15 <= v <= float(b) + 1e-15
        assert b - a <= Q(2, 10**14)
    rng = np.random.default_rng(231 + k)
    s, f, d, c = [
        rng.uniform(*z, size=20000)
        for z in ((0.8, 2), (2.8, 5.4), (0, 0.2), (0.43, 0.67))
    ]

    def response(t):
        return gammainc(k, f * (t - d)), gammainc(k, s * (t - d))

    a, b = response(c)
    for sign, g in [(1, 1), (-1, b / a)]:

        def r(t):
            x, y = response(t)
            return (g * x - y) / (g * x + y)

        assert np.min(sign * (5 * r(0.4) - 4 * r(0.3))) > 0.02
        assert np.min(sign * r(0.8)) > 0


def test_every_rational_certificate_uses_strict_margin():
    results = list(certificate())
    assert [r["stages"] for r in results] == [1, 2, 3]
    assert all(min(Q(r["stable"]), Q(r["switch"])) > MARGIN for r in results)


def test_corner_margins_bound_both_orientations():
    a, b, low, high = BOX
    for k, s, f, d in product((1, 2, 3), (a, b), (low, high), (Q(0), Q(1, 5))):
        lower = margins(k, (d, d), (s, s, f, f))

        def r(t):
            return gammainc(k, float(f) * (t - float(d))) / gammainc(
                k, float(s) * (t - float(d))
            )

        for m, sg, g in zip(lower, (1, -1), (1, 1 / r(0.67)), strict=True):

            def normalized(t):
                return (g * r(t) - 1) / (g * r(t) + 1)

            out = sg * (5 * normalized(0.4) - 4 * normalized(0.3))
            assert 0.02 < float(m) <= out + 1e-12


def test_rational_response_outside_class_can_break_the_rule():
    def r(t):
        x, y = [(u * t) ** 3 / (1 + (u * t) ** 3) for u in (Q("4.6"), Q(2))]
        return (x - y) / (x + y)

    assert 5 * r(Q(".4")) - 4 * r(Q(".3")) < 0 < r(Q(".8"))
    with pytest.raises(ValueError):
        step(3, 0.4)
