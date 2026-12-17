"""Check the sharp any-width bound against independent linear programs and examples."""

from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

from scripts.rate_cone import bank
from scripts.rate_floor import quartet


def discrete(y, i, j):
    # Normalize exponentials by their total rise. Include the step and linear limits.
    s = np.array([0, 1, i, j])
    z = np.linspace(0, 1, 1001)
    v = 1 - z[:-1, None] ** s
    rays = np.vstack((np.ones(4), v / v[:, 3:], s / j)).T
    a = np.column_stack([np.vstack((rays, -rays)), -np.ones(8)])
    obj = np.zeros(a.shape[1])
    obj[-1] = 1
    ans = linprog(
        obj,
        A_ub=a,
        b_ub=np.r_[y, -y],
        bounds=[(None, None)] + [(0, None)] * (len(obj) - 1),
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    assert ans.success, ans.message
    return ans.fun


@pytest.mark.parametrize("i,j", [(2, 3), (2, 11), (4, 64), (5, 7)])
def test_linear_program(i, j):
    for delta in product((0, 1, 4), repeat=3):
        y = np.cumsum([0, *delta])
        low, high = bank(y.tolist(), i, j)
        assert 0 <= low <= high <= 6 and high - low < F(1, 10**11)
        assert bank((17 - 2 * y).tolist(), i, j) == (2 * low, 2 * high)
        gap = discrete(y, i, j) - float(low)
        assert -1e-7 <= gap < 0.00015


@pytest.mark.parametrize("i,j", [(2, 3), (2, 12), (4, 64), (8, 24)])
def test_one_clock_can_be_best_at_any_width(i, j):
    t = (0, 1, i, j)
    z = F(7, 8)
    for sign in (-1, 1):
        e = F(1, 200)
        y = [1 - z**k + sign * e * (-1) ** m for m, k in enumerate(t)]
        assert quartet(y, i, j)[0] <= e <= quartet(y, i, j)[1]
        lo, hi = bank(y, i, j)
        # With the other orientation a late slope increase can still exclude mixtures.
        late_chord = y[1] + (i - 1) * (y[3] - y[1]) / (j - 1)
        expected = e if sign == 1 else max(0, (late_chord - y[2]) / 2)
        assert lo <= expected <= hi
    y = [2 - z**k - F(2, 7) ** k for k in t]
    assert bank(y, i, j)[0] == 0
    assert quartet(y, i, j)[0] > 0


def test_boundary():
    assert bank([1, 1, 1, 1], 2, 3) == (0, 0)
    assert bank([1, 2, 2, 2], 2, 3) == (0, 0)
    assert bank([0, 1, 4, 64], 4, 64) == (0, 0)
    assert bank([0, 1, 4, 64 - F(1, 10**20)], 4, 64)[0] == 0
    with pytest.raises(ValueError):
        bank([0, 1, 0, 2], 4, 64)
    with pytest.raises(ValueError):
        bank([0, 1, 2, 3], 2, 2)
