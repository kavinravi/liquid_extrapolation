import math
from fractions import Fraction
from itertools import combinations

import numpy as np

from scripts.count_spectrum import H, basis, split, study


def evaluate(coef, t):
    d = len(coef) - 1
    return sum(w * math.comb(d, j) * t**j * (1 - t) ** (d - j) for j, w in enumerate(coef))


def test_subdivision_and_sine_identity():
    for n in range(16):
        co = basis(n)
        left, right = split(co)
        for t in (Fraction(0), Fraction(1, 3), Fraction(1)):
            assert evaluate(left, t) == evaluate(co, t / 2) * 2 ** (H - 1)
            assert evaluate(right, t) == evaluate(co, (1 + t) / 2) * 2 ** (H - 1)
            val = evaluate(co, t) / math.factorial(H - 1)
            theta = math.acos(2 * float(t) - 1) / 2
            ref = n**2 if not theta else (math.sin(n * theta) / math.sin(theta)) ** 2
            assert abs(float(val) - ref) < 1e-10


def test_all_two_length_designs_and_a_nonlocal_maximum():
    for a, b in combinations(range(1, 9), 2):
        r, rows = study((a, b))
        assert r["identified"] == (b - a == 1)
        for v in rows:
            assert v["lower"] == v["upper"] == 2 * ((v["h"] - a) ** 2 + (v["h"] - b) ** 2)
    r, rows = study((1, 7, 8))
    assert r["lower"] > 2 * r["local"]
    u = np.exp(2j * np.pi * np.arange(1, 8001) / 16002)
    mean = (u + u**7 + u**8) / 3
    for v in rows:
        worst = np.max((2 - 2 * (mean * u ** (-v["h"])).real) / (1 - abs(mean) ** 2))
        assert float(v["lower"]) - 0.001 <= worst <= float(v["upper"]) + 1e-8
