import numpy as np
import pytest

from phase import simulate, SLOPE, OMEGA
from scripts.phase_scans import analyze, schedules


@pytest.mark.parametrize("n", [2, 3, 4, 8])
def test_first_unsupported_change(n):
    x = schedules(20, n)
    x = np.repeat(x, 3, 1)
    x[..., 1] /= 3
    rows = list(analyze(x, simulate(x, "spin"), [OMEGA, SLOPE, 0], {}))
    assert len(rows) == n
    assert max(r["supported"] for r in rows) < 1e-9 and rows[-1]["rms_truth"] < 1e-9
    assert all(r["distinguishable"] == len(x) for r in rows[:-1])
    assert max(r["refinement"] for r in rows) < 1e-8
    x[0, 1, 0] = 0
    with pytest.raises(ValueError):
        list(analyze(x, simulate(x, "spin"), [OMEGA, SLOPE, 0], {}))
