from fractions import Fraction

import numpy as np
import pytest

import scripts.edge_check as edge
from volume.diagnostics import cube, kernel


def test_one_history_and_union_bound():
    assert edge.union_bound(Fraction(1, 5), 1, 1) == 0
    assert 0 < edge.union_bound(Fraction(1, 5), 16 * 24576, 24) < Fraction(15, 1000)
    assert edge.union_bound(Fraction(1, 4), 16 * 24576, 24) < 0.54
    assert edge.separation_bound() > Fraction(535, 1_000_000)
    assert edge.check_solution() < 1e-10


@pytest.mark.parametrize("n", [8, 32, 128])
def test_mean_and_dense_transfer(n):
    row, saved = edge.test_case(n)
    t = saved["commands"][None, :, 1]
    a, b = [kernel(t, saved[k + "_speed"][None, :]) for k in ("baseline", "altered")]
    mse, worst, *_ = cube(b - a)
    np.testing.assert_allclose(np.sqrt(mse), row["tracer_rms"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(worst, row["max_gap"], atol=1e-12, rtol=0)
    assert row["mean_gap"] == pytest.approx(0.00190350881673, abs=2e-13)
    for m, tag in ((a, "linear"), (b, "altered")):
        out = m[0] @ saved["signs"]
        np.testing.assert_allclose(out, saved[tag + "_flux"], atol=1e-12, rtol=0)
