import math
from random import Random

import numpy as np
import pytest
from scipy.special import jv, roots_legendre

from scripts import mixing_paths as s


def test_magnitude_pmf_by_radial_quadrature():
    z, w = roots_legendre(200)
    r = (z + 1) / 2
    for idx in (1, 3, 15):
        cdf, _ = s.shifts(idx)
        n = np.arange(len(cdf))[:, None]
        p = jv(n, 3 * idx * r) ** 2 @ (2 * r * (1 - r**2) * w)
        p[1:] *= 2
        np.testing.assert_allclose(np.diff(np.r_[0, cdf]), p, atol=2e-14, rtol=0)
    with pytest.raises(ValueError, match="Nonpositive"):
        s.shifts(0)


def test_actual_kernel_change_below_bound():
    for idx in (2, 20, 128, 513, 2048, 4096):
        cdf, _ = s.shifts(idx)
        mass = np.maximum(0, 1 - (np.arange(len(cdf)) / (3 * idx)) ** 2) ** 1.5
        mass[1:] *= 2
        mass /= mass.sum()
        actual = 0.5 * np.abs(np.diff(np.r_[0, cdf]) - mass).sum()
        assert 0 < actual < s.tv(idx)


def test_exact_sampling_on_two_integer_scales():
    rng = Random(792989)
    for idx in (2, 2**350 + 11):
        sample = np.array([s.integer_shift(rng, idx) / idx for _ in range(32768)])
        assert sample.max() <= 3 and sample.min() >= -3 and abs(sample.mean()) < 0.03
        assert abs(np.mean(sample**2) - 1.5) < 0.04


def test_recover_all_coordinates_from_shift_stream():
    table, _ = s.table(8)
    data = s.sample(63990, 8, [4, 512], table)
    cursor = 0
    bits = 0
    for code, row, bound in zip(data["codes"], data["logr"], data["cost"], strict=True):
        z = [1, 0]
        tv = 0
        for step, word in enumerate(code.tolist(), 1):
            n = word >> 2
            shift = int.from_bytes(data["magnitudes"][cursor : cursor + n], "little")
            cursor += n
            hold = word & 1
            index = abs(z[hold])
            if index >= len(table):
                assert shift <= 3 * index
                tv += s.tv(index)
            elif index == 0:
                assert shift == 0
            z[1 - hold] += -shift if word & 2 else shift
            bits = max(bits, shift.bit_length())
            assert row[step] == 0.5 * math.log(sum(x * x for x in z))
            if step in (4, 512):
                assert bound[int(step == 512)] == tv
    assert cursor == len(data["magnitudes"]) and bits > 64
