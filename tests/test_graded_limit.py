import numpy as np
import pytest

from pulses.systems import C, solve
from scripts.graded_limit import simulate
from scripts.hidden_band import hidden
from volume.diagnostics import cube, kernel


@pytest.mark.parametrize("j", [0, 1, 10, 40])
def test_target_and_entry_time(j):
    _, band = hidden(8)
    row, d = simulate(band, j)
    dt = np.full((1, len(d["u"])), row["dt"])
    a, b = [kernel(dt, d[key][None]) for key in ("linear_speed", "speed")]
    mse, sup, _, _ = cube(b - a)
    assert np.sqrt(mse[0]) / 2 == pytest.approx(row["rms_floor"], abs=3e-12)
    assert sup[0] / 2 == pytest.approx(row["max_floor"], abs=3e-12)
    r = np.array([row["drive"]])
    end, mean = solve(r, row["dt"], band.field)
    assert r[0] - end[0] == pytest.approx(d["state"][0], abs=2e-11)
    assert 1 + C * (r[0] - mean[0]) == pytest.approx(d["speed"][0], abs=2e-11)
    assert row["horizon"] <= 8 and row["ratio"] > 0
