from itertools import combinations, product

import numpy as np
import pytest

from scripts import switch_metric as m


@pytest.mark.parametrize("d", [2, 3, 4, 5, 8, 12])
def test_scaled_metric_rows(d):
    rng = np.random.default_rng(1922 + d)
    rates = rng.uniform(0.1, 1, d - 1)
    w = tuple(i % 3 for i in range(d - 1))
    a = m.matrices(w, rates)
    s = np.cumprod(np.r_[1.0, rates])
    b = rng.normal(size=(d, d))
    metric = b.T @ b
    c = a @ metric - metric @ a
    for last in (False, True):
        h = m.system(w, rates, last)
        v = [s[j] * metric[i, j] for i, j in combinations(range(d), 2)]
        v.extend((np.diff(metric.diagonal()) * s[1:] * rates)[: d - 2 + int(last)])
        y = [s[j] * k for j in range(d - 1) for i in range(j + 1) for k in c[:, i, j]]
        if last:
            y.append(s[-1] * c[w[-1], -2, -1])
        np.testing.assert_allclose(h @ v, y, atol=3e-14, rtol=1e-12)
        np.testing.assert_allclose(np.linalg.lstsq(h, y, rcond=None)[0], v, atol=2e-12)


def test_repeated_commands_and_support():
    # A path with immediately repeated colors reaches the final axis earlier.
    for w in product(range(3), repeat=4):
        matrices = m.matrices(w, [1.0, 0.1, 0.01, 0.001])
        v = np.eye(5)[:, 0]
        for k in w:
            v = matrices[k] @ v
        assert v[-1] == pytest.approx(1e-6)
        if all(a != b for a, b in zip(w, w[1:])):
            operator = m.system(w, [1.0, 1e-12, 0.01, 1e-15], True)
            assert np.linalg.matrix_rank(operator) == 14
    singular = m.system((0, 0), [1.0, 0.1], True)
    assert np.linalg.matrix_rank(singular) < singular.shape[1]
