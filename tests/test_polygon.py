import itertools
import math

import mpmath as mp
import numpy as np
import pytest
import torch

from innovation import multiplier
from scripts.polygon import designs, moments, periods, phase_error


@pytest.mark.parametrize("k,q", [(0, 1), (2, 8), (8, 2)])
def test_sign_characteristic_by_enumeration(k, q):
    n = 5
    a = math.exp(-k / n)
    bias = math.erf(math.sqrt(q / (2 * n)))
    paths = np.array(list(itertools.product([-1, 1], repeat=n)))
    signs = np.repeat(paths, len(paths), axis=0)
    bits = np.tile(paths, (len(paths), 1))
    w = np.prod((1 + a * signs[:, 1:] * signs[:, :-1]) / 2, 1) / 2
    w *= np.prod((1 + bias * signs * bits) / 2, 1)
    assert sum(w) == pytest.approx(1)
    for kind, angle, radius, extra in designs(n):
        if kind == "chord":
            x = torch.tensor(0.7 / math.sqrt(n), dtype=torch.double)
            u, v = multiplier(x, extra["vertices"])
            assert complex(u, v) == pytest.approx(complex(radius * mp.expj(angle)))
        y = float(radius**n) * np.sin(bits.sum(1) * float(angle))
        row = moments(n, k, q, angle, radius)
        assert float(row["signal"]) == pytest.approx(w @ (y * signs[:, -1]))
        assert float(row["risk"]) == pytest.approx(w @ (y - signs[:, -1]) ** 2)
        best = float(row["scale"]) * y
        assert float(row["benefit"]) == pytest.approx(1 - w @ (best - signs[:, -1]) ** 2)


def test_combined_period_and_powers():
    for degree in [1, 2, 3, 4]:
        sizes, steps, period = periods(384.3, degree)
        phases = np.array(steps) / sizes
        for count in [-301, -1, 0, 11, period]:
            result = np.exp(2j * math.pi * count * phases).prod()
            assert result == pytest.approx(np.exp(2j * math.pi * count / period), abs=3e-12)
        assert max(phase_error(sizes, steps, 256, np.float64)) < 1e-12
        with pytest.raises(ValueError, match="power of two"):
            phase_error(sizes, steps, 17, np.float32)
