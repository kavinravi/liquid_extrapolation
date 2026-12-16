import math
from fractions import Fraction

from scripts.count_weights import ADVERSARY, LENGTHS, certificate, enclose, reward


def test_phase_witnesses_include_local_limit():
    for _, h, x, z in ADVERSARY:
        for k in LENGTHS:
            n = h - k
            value, derivative, curvature = reward(n, x, z)
            if x == 1:
                a, b = 1, -n / 2
            else:
                u = math.acos(x)
                a, b = math.cos(n * u / 2), -math.sin(n * u / 2) / math.sin(u)
            ref = a + float(z) * b
            for actual, expected in zip(
                (value, derivative, curvature), (ref**2, 2 * b * ref, b**2), strict=True
            ):
                assert abs(float(actual) - expected) < 1e-12


def test_exact_gap_and_weight_enclosure():
    q = Fraction
    assert list(enclose([[q(0), q(2)], [q(1), q(-4)]], [q(3), q(1)])) == [7, q(3, 2)]
    tests, _, allocation, lo, hi = certificate()
    assert len(tests) == 16
    assert q("12.07915139768") < lo <= hi < q("12.07915139770")
    assert all(0 < a["radius"] < q("0.000003") < a["mass"] for a in allocation)
