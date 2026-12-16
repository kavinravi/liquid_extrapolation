import math

import pytest

from scripts import torus_diagnostics as td


def test_full_deployment_coverage():
    assert len(td.deployments("picard_zero_4_1")) == 14
    assert "picard_unit_4_small_2" in td.deployments("mean_small_4")
    assert len(td.deployments("flex_physical_4")) == 6
    assert td.deployments("field") == ()


def test_error_cancellation_and_pooling():
    def row(a, d, keep=True):
        result = {"eligible": keep}
        for t in td.TIMES:
            result[t] = str(abs(a + d))
            result["adaptive_" + t] = str(abs(a))
            result["solver_" + t] = str(abs(d))
            result["cross_" + t] = str(2 * a * d)
        return result

    sample = [row(1, -0.5), row(2, 1, False)]
    result = td.aggregate(sample)
    assert result["qualified"] == 1 and result["n"] == 2
    assert result["short"] == 1.75 and result["actual_mse_short"] == 4.625
    assert result["cross_short"] == 1.5 and result["negative_short"] == 1
    assert result["adaptive_wins_short"] == 1
    with pytest.raises(ValueError, match="Invalid MSE"):
        td.component(row(1, -0.5) | {"cross_short": "0"}, "short")
    with pytest.raises(ValueError, match="Invalid MSE"):
        td.component(row(1, 1) | {"cross_short": str(3), "short": str(math.sqrt(5))}, "short")
