import numpy as np
import pytest

from scripts import rotation_memory as rm
from scripts.rotation_order import counts


@pytest.mark.parametrize("m", [3, 4])
def test_means_and_durations(m):
    means, determinant = rm.design(m)
    assert determinant == {3: -16384, 4: 288}[m]
    for p in (1, 4, 23):
        n, lengths, rows = rm.holds(m, p)
        total = lengths[-1]
        integral = total * rows[-1, :3]
        for j in reversed(range(len(rows) - 1)):
            total = n * total + lengths[j]
            integral = n * integral + lengths[j] * rows[j, :3]
            np.testing.assert_allclose(integral / total, means[j], rtol=0, atol=1e-15)
        assert n * total == pytest.approx(1) and min(lengths) > 0


def test_site_index_and_normalized_powers():
    assert rm.physical(3, 1)["sites"] == 729
    assert float(rm.power_check(4, 2)["relative_error"]) < 1e-100
    with pytest.raises(ValueError):
        rm.design(2)


@pytest.mark.parametrize("m,through_six", [(3, 137), (4, 577)])
def test_polynomial_rank(m, through_six):
    results = list(counts(m, 6))
    assert all(r["rank_mod_1009"] == r["d"] for r in results)
    assert results[-1]["summary"] == through_six
    assert [r["summary"] == r["log_signature"] for r in results] == [True] * 4 + [False] * 2
